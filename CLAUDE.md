# AGENTS.md

This file provides guidance to AI coding agents when working with code in this repository.

Dashboard browser CI uses Ubuntu 24.04 because the locked Playwright release
does not support Chromium installation on Ubuntu 26.04.

## Project Overview

The package initializer disables Loguru variable-value traceback annotations
before logger import; retain this for CLI, plugin and spawned-process privacy.
Node sinks independently pass `diagnose=False`. A node started with `SKULK_HOME`
keeps its default staging directory inside that home. Settings broadcasts omit
staging paths and override fields the operator never set.

Native host stream RPC cancellation uses the selected application's signed cleanup
grace for readiness, input and output. Owner authority remains effective through
pending terminal/end delivery after execution-scope cleanup; sibling roots retain
their independent lifetimes.
Protected RPC admission reserves separate32 ordinary and96 stream-operation slots
at both peers, preventing long-lived control roots from starving media progress.
Queued response cancellation retains ownership through its sanitized acknowledgment
and withdraws only that call; uncertain partial writes still fence the connection.

Experimental delegated capability chat lives in `api/inference_gateway.py`.
Its gateway key uses `utils/runtime_files.py` for owner-only POSIX/Windows
custody, bounded reads and durable complete-before-publish/no-replace creation.
Keep concurrent identities stable and refuse unsafe existing state without
rotating keys. This does not enable Windows capability hosting.
Core owns generic catalog-to-model discovery, direct owner request admission,
short-lived gateway signatures and chat wire adaptation. Capabilities own their
accounts, upstream HTTP and independent delegation/budget/policy enforcement.
Capability model IDs do not fabricate mounted model instances. Never add a
provider credential or provider-specific client to this generic path. Cached
catalog reads run concurrently with bounded deadlines; response cleanup owns
provider cancellation and receiver retirement before its first SSE yield.
Version 0.2 signs bounded request-body references and transfers the bytes through
existing bidirectional provider media. Upload failure/disconnect owns cleanup
before response iteration. Keep attachment interpretation in the capability;
native text/vision execution refuses document parts before normalization.
V2 model features distinguish text-file and PDF support. Dashboard documents are
stored in browser-local IndexedDB (`store/chatDocuments.ts`) and hydrated into
one request; localStorage holds conversation references, not document bodies.
Missing files and unsupported destinations must never be silently omitted.

Explicit client continuation uses `api/inference_continuation.py`: detached
client proofs bind the exact HTTP body and a same-provider continuation/chat
descriptor relationship. Core holds no continuation private keys or provider
checkpoints. Receipt lookup uses its own signed operation domain and cannot
replay inference. Hold receipts and success until transport completion. Preserve
fixed 503 uncertainty for lookup half-close, receive and cleanup failures. Bound
iterator cleanup and attempt provider cancellation even after a close failure;
never convert caller task cancellation into successful receipt delivery. Preserve
early provider refusals when their output closes input during upload. Streaming
has no aggregate generation cap; collected responses retain a memory guard.
Dashboard client keys stay nonextractable in origin-local IndexedDB
(`store/chatContinuation.ts`). Only public grants, receipts and pending attempt
fences enter conversation metadata. Preserve exact public tool rounds, summaries
and whitespace separately from display content; verify committed fingerprints.
Never silently recover missing assistant text or restart an uncertain request.

Browser history, document blobs and retained conflicts share schema version two
of `skulk-chat-history-v2` (`store/chatDatabase.ts`). Resume legacy blob migration
before retiring old storage. Validate/claim new references atomically with history
and check canonical plus retained references in the GC deletion transaction.
Preserve unexpired foreign staging; expire unused staging after 24 hours and
abort collection on unreadable references. Quarantine complete local conversation
intent durably before clearing conflicting writes. `ChatRetainedEdits` explicitly
forks visible history or adopts canonical state; forks reset identity, continuity,
tool history and affinity. Failed custody stays in-process, never a successful save.

All ordinary/acknowledged chat saves share `store/chatCoordination.ts`: changed-field
CAS in authoritative versioned IndexedDB
`skulk-chat-history-v2` snapshots. `skulk-chat-v2` localStorage is only a bootstrap
cache; first migration imports legacy history. Fence asynchronous adoption by
committed revision. Preserve per-conversation writer ownership through tools
and final storage on HTTPS/localhost, while allowing other conversations to run.
Ordinary HTTP keeps transactional saves/per-tab ownership; protected continuation
requires a secure context. Retain ordered local edits across database-open failure.
Foreign deletion/reassignment requires explicit selection and retains the draft.
Keep conversation model identity immutable even while empty; substantive field
writes compare it too. Reverify recovered receipts against refreshed public
history under conversation writer ownership before acknowledging them.
Refresh committed
history before send; a stale subscriber must never replace a pending nonce.
Require preparation acknowledgment for continuation/documents, retain drafts on
refusal, keep reset controls after withdrawal, and check cancellation before
creating another model attempt. Restore the preceding attempt if canceled before
HTTP invocation; failed restoration keeps the pending fence. Native image input
keeps its existing bounds.


Native installed preservation lives in `store/preservation_export.py`; complete
card-selected mappings live in `store/preservation_closure.py`. Offline recovery
lives in `store/preservation.py` and
`store/preservation_cli.py` (`skulk-preservation`, also `skulk preservation`).
It creates a new home with ordinary model-store and custom-card records in one
publication; it never instantiates a second writer for a live store. Receiver
owner trust is explicit, registry proof uses the packaged root, and code
authorization is separate from provenance acceptance. The preservation reader
retains additive descriptive properties and string
vocabularies; artifact/file and envelope contracts stay strict. Runtime admission
remains independent. Recovery observations use
installed-card schema 3; legacy sidecar serialization stays unchanged. See
`website/docs/model-preservation.md` for supported companions, conservative multi-member custom admission and limits.
`plan` is inventory only; `preserve` is a local private snapshot, not a lease on
a live store. Processor/vLLM direct-Hub loaders require separate offline adapters.
The `pyinstaller40` entry point in `_pyinstaller/` includes the public core's
JSON schemas, distribution metadata and the exact PMF adapter source used by
converter receipts in frozen builds. Keep the resource
closure test separate from actual desktop signing and release qualification.

Core-owned preservation jobs live in `store/preservation_host.py`, with private
SQLite state in `store/preservation_journal.py` and known owned byte subprocesses
in `store/preservation_worker.py`. `LibraryHost` (`store/library_host.py`) owns its lifetime on the computer the operator chose for the Sovereign Library, which need not host the Model Store; do not instantiate another live writer. With a local store, Preserve uses that
store's mutation fence until its worker stops; archive-only Check does not hold
the canonical store fence. `api/preservation.py` adds operator-gated private
inventory, built-in archive setup, exact plans, idempotent jobs and cancellation
on the Core API, never the unauthenticated store-file listener.
`api/preservation_forwarding.py` sends `/preservation` requests from a node
without an owner to the store host (the node whose artifact-inventory
telemetry reports `store_host`): local operator check first, then a direct
Origin-less fabric request marked `x-skulk-preservation-hop`, which is never
forwarded again. Never name that header `x-forwarded-*`: the operator boundary
treats forwarding headers as a proxied request and refuses it.

Mounted preservation I/O uses `preservation_io.py`: two effect slots and a separate capped
availability pool, 250-ms reused probes, cancellation draining and retained directory
leases. Journal ownership is released only after actual filesystem work finishes.

Explicit trusted-operator folder setup (`preservation_folders.py`) reviews one
existing private folder or one new leaf below an already mounted parent. Consent
binds a ten-minute review to parent/root device and inode. No recursive mount
creation or fallback is allowed. Private signing custody stays on Core; enrolled
folders retain only `archive-trust.json` public verification keys. Incomplete
snapshot setup blocks byte work until explicitly repaired on the recorded root.
The journal lists bounded private locations directly and retains a default for
new copies; existing copies/plans/jobs keep their original location. Only these
setup controls accept an operator path, outside cards and governed copy inputs.

An already opened archive descriptor crosses into the worker, whose process-local
cwd pins that filesystem. Private snapshot staging stays outside mounted archives
and capability generations; capture checks snapshot and archive free space on
their actual filesystems, combining the requirement when they share a device.
Before publication the worker waits for the journal's durable expected-manifest
acknowledgement; parent EOF exits the worker. Source and frozen launches use the
known entry (`_preservation-worker` for frozen Core), never a browser command/path.

Library placement: the holder keeps `LibraryRecord` in
`SKULK_DATA_HOME/library-host.json` and announces `NodeLibrary` on TELEMETRY;
every node remembers the newest one, so an offline Library is unreachable, never
unset. Highest revision wins, a tie is a visible conflict, and nothing falls back
to another computer or drive. Never move this into shared cluster config or
State. `api/library_host.py` serves `/store/sovereign/host*` from any node and
never returns paths. `store/library_browse.py` answers Find before a Library
exists and hands only source choices and public caches to the created one.
`store/library_store.py` and `api/library_store.py` save from and restore to a
Model Store on another computer; the store's computer stays its only writer.
Windows can use but not hold a Library.

Page/capability closure does not own Core work. Restart fails/cancels jobs that
could not publish and retains uncertainty only with an expected manifest. An
explicit successful Check binds the verified copy to the original expected model,
location and manifest, then marks it reconciled without replaying the capture.
Verification remains available when the uncertainty limit blocks new captures.
`store/preservation_delivery.py` owns separately reviewed public publication and
receive-only HTTP(S) invitations. Publisher custody is separate, metadata review
never hashes weights, and full verified staging waits for durable parent intent
before atomic public-copy publication. Candidate invitation keys require explicit
exact-copy acceptance and never grant registry authority. A fresh specialized
receive-resume action retains the original job/plan, stage inode and cumulative
allowance; no restart/replay resets its budget. Accounting stays outside public
copies. Output-parent and work custody are checked before effects. Metadata
uploads are purpose bounded; the governed private-copy SDK contract stays intact.
`GET /preservation/public-copies/{copy_id}/review` authenticates every public
member's original terms/notices offline under enrolled trust, including supported
PMF source signatures. Its all-or-nothing view is bounded to 48,000 JSON bytes;
no weights, network, conversion or effects occur, and current byte health or
redistribution rights are not inferred. Public PMF transport remains separate.
The host supports private Preserve/Check, public publication/receiving/sharing and
complete kit recovery. Standalone tools remain independently usable. See the API guide
and both architecture references for current contracts and remaining boundaries.


Native preservation jobs write draft PMF 0.1 via `store/preservation_pmf.py`.
Metadata, full-byte verification and restored evidence dispatch on explicit
signing domains; existing v1 copies/kits remain readable. The optional source
profile retains the exact original signed capture and cards. Both source and
PMF signatures must satisfy enrolled archive trust; registry proof and code
consent remain independent. Live publication rechecks the retained PMF/source
projection. Public publication explicitly converts a private PMF to its original
v1 selection in private staging, then applies the existing terms/sanitization and
separate publisher signature. This starts no serving. PMF kit v2 remains usable
through standalone tools without Core; generic profiles do not imply Skulk
runtime support. Automatic Library restore currently supports the lossless
preservation profile signed by the enrolled source keys.

Skulk is a distributed AI inference system that connects multiple devices into one cluster. It runs large language models across machines using MLX as the inference backend and libp2p for peer-to-peer networking. Skulk began as a fork of exo and has substantially diverged.

## Build & Run Commands

```bash
# Build the dashboard (needed to serve the web UI; a headless node can run
# without it, in which case the API serves without the dashboard)
cd dashboard-react && npm install && npm run build && cd ..

# Run skulk (starts both master and worker with API at http://localhost:52415)
uv run skulk

# Run with verbose logging
uv run skulk -v   # or -vv for more verbose

# Run with centralized logging (requires Vector + VictoriaLogs)
uv run skulk 2>/dev/tty | vector --config deployment/logging/vector.yaml

# Run tests (excludes slow tests by default)
uv run pytest

# Run all tests including slow tests
uv run pytest -m ""

# Normal signed native owner/child startup qualification (disposable fixture)
uv run python scripts/qualify_native_startup.py --help

# Run a specific test file
uv run pytest src/skulk/shared/tests/test_election.py

# Run a specific test function
uv run pytest src/skulk/shared/tests/test_election.py::test_function_name

# Type checking (strict mode)
uv run basedpyright

# Linting
uv run ruff check

# Format code (using nix)
nix fmt
```

The CUDA pod image workflow (`.github/workflows/cuda-image.yml`) checks
`dev` pushes against the Dockerfile, both pod scripts, `.python-version`
and the first `llama-cpp-python` version in `uv.lock`. Keep
`deployment/cuda/image-inputs.sh` and the workflow paths in sync with the
Dockerfile. Unrelated lock changes and superseded inputs skip the build.
Manual dispatch can still build a chosen revision. Builds queue one at a
time and push a commit tag. Before moving `latest` to that digest, the
workflow fetches `dev` again and requires matching image inputs.

Managed CUDA engine wheels disable `GGML_NATIVE` to avoid inheriting CI-host CPU
instructions. The CUDA wheel installs and resolves NVIDIA CUDA, cuBLAS and NCCL
runtime libraries from their official Python packages.
For a CUDA-only packaging revision, the engine-wheel workflow's
`publish_variant=cuda` publishes both CUDA architectures while preserving the
unchanged Vulkan package.
The llama-server engine wheel workflow runs on `dev` pushes only when its CUDA
or Vulkan package or workflow changes. The separate audio.cpp wheel workflow
runs on music-package changes in PRs and on `dev`; both workflows refresh Linux
APT metadata and retry once when a security mirror retires a package revision.
Wheel publication in either workflow remains an explicit manual dispatch.
The audio.cpp speech engine is a separate package and pin from the music
engine: `packaging/skulk-audio-cpp-speech/` (`pin.json` holds the source
revision, v0.9.7, the compiled speech families, the model spec digests and the
license list; `assemble.py` fills one template per variant and refuses a
checkout or spec that differs from the pin). The
`audio-cpp-speech-engine-wheel` workflow builds Linux CPU (amd64, arm64),
Vulkan (amd64) and CUDA 12.9 (amd64, arm64) candidates on pull requests that
touch the package, and a manual dispatch with `publish=true`,
`publish_run_id` and `publish_sha256` promotes the named wheels of an earlier
run without rebuilding (`scripts/verify_audio_cpp_speech_promotion.py`). The
music packages and their v0.8.2 pin are untouched by it.
The audio.cpp Vulkan build applies a SHA-pinned MiniMax-only F32 matmul policy
after the released sampler correction. It preserves the upstream F16 KV cache
and other families/backends; a native graph-policy check runs before packaging.
Candidate artifacts do not update Skulk's qualified package inventory or claims.
The audio.cpp CUDA build matrix emits separate Linux amd64 L40S (SM 8.9)
and arm64 GB10 (SM 12.1) artifacts. CUDA retains upstream Philox; the CPU/Vulkan
fallback RNG patch does not apply. Promotion requires a successful prior build
and SHA-256 pins: all three CPU filenames, or one exact GPU filename when
multiple GPU platforms are downloaded. Only verifier-returned, attested paths
are published. A build artifact alone does not authorize a reader pin or claim.

`uv` is the canonical Skulk runtime path on macOS, including the official
`mlx` + `mlx-metal` wheel stack. Nix is kept for formatting, flake-based
validation, and reproducible development shells; it should not silently swap
in a different MLX runtime contract.

The Comfy LTX candidate workflow also evaluates hash-bound inpainting methods
from `ComfyUI-LTXVideo` revision `44c8a36b7c31ee00b4271daed11dc2a4aa481140`.
Its numerical checker requires `--ltx-comfy-source` beside the existing LTX and
Comfy reference paths. The macOS candidate job gets its exact Kornia oracle
dependency from locked `uv` development dependencies. This checks the packaged
green/mask, pyramid-blend and reference-audio math without loading weights or
initializing an upstream plugin; it does not enable a new runtime feature or
replace physical model qualification. See `CONTRIBUTING.md` for the workflow.

## Docs Build Commands

```bash
# Install Docusaurus dependencies (one-time)
cd website && npm install && cd ..

# Full docs build (OpenAPI → TypeDoc HTML → Docusaurus)
uv run python scripts/build_docs.py

# Dev server for the docs site (hot-reload, no TypeDoc/OpenAPI regen)
cd website && npm run start

# Regenerate only the OpenAPI MDX (after changing API endpoints)
uv run python scripts/export_openapi.py && cd website && npm run gen-api-docs && cd ..
```

Docs source lives in `website/docs/`. Generated content:
- `website/docs/api/` — MDX generated by `docusaurus-plugin-openapi-docs` from the OpenAPI spec (gitignored)
- `website/static/typedoc/` — TypeDoc HTML reference (gitignored)
- `website/build/` — final Docusaurus output (gitignored)

Preferred public guides live at `https://docs.foxlight.ai/skulk/` and
`https://docs.foxlight.ai/skulk/next/`. The Pages workflow copies the current
`SiteMetadata` wrapper into each channel before building, so even an older
stable checkout emits the matching preferred canonicals in HTML and client
navigation. Run `node --test website/tests/docs-canonical.test.cjs` for the
mapping policy and the focused presentation/export Python tests. The published
Pages artifact omits duplicate-host sitemaps but retains API exports and TypeDoc.
After building, run `python3 scripts/check_docs_canonicals.py` with the matching
`--base-url` to check every rendered page's canonical and Open Graph URL.

Deploy (`.github/workflows/docs.yml`): a push to `main` OR `dev` publishes TWO live sites in one GitHub Pages deploy: the **stable** docs built from `main` at `/Skulk/` and the **next** docs built from `dev` at `/Skulk/next/`. A build matrix builds each branch's current content (baseUrl set via `DOCS_BASE_URL`, channel banner via `DOCS_CHANNEL`), and the deploy job assembles them (stable at root, next under `/next/`). There are no Docusaurus version snapshots to maintain: each site is rebuilt live from its branch, so a push to either rebuilds and redeploys both. PRs build the PR's own docs as a validation artifact only.

Successful push builds additionally export `openapi.json` and `docs-export.json`
in each channel. `scripts/publish_docs_export.py` records the exact matrix
checkout revision, workflow run ID, generated contract digest, original sidebar
digest and tracked guide/image hashes. Independently branded documentation
consumers retrieve that public revision and verify identities rather than
re-exporting an API from an arbitrary branch head. Publication rejects obsolete
workflow runs before the Pages upload; failed builds retain the last working
site. No product implementation or operator configuration enters these exports.

## Pre-Commit Checks (REQUIRED)

**IMPORTANT: Always run these checks before committing code. CI will fail if these don't pass.**

```bash
# 1. Type checking - MUST pass with 0 errors
uv run basedpyright

# 2. Linting - MUST pass
uv run ruff check

# 3. Formatting - MUST be applied
nix fmt

# 4. Tests - MUST pass
uv run pytest
```

Run all checks in sequence:
```bash
uv run basedpyright && uv run ruff check && nix fmt && uv run pytest
```

If `nix fmt` changes any files, stage them before committing. The CI runs `nix flake check` which verifies formatting, linting, and runs Rust tests. A PR touching the networking crate's wire surfaces (swarm.rs, discovery.rs, zenoh_session.rs, its Cargo.toml, or the root workspace Cargo.toml/Cargo.lock) must update `rust/networking/WIRE_COMPAT.md`: bump `NETWORK_VERSION` and record it for wire-behavior changes, or record the wire-neutrality judgment (CI enforces via the wire-compat-guard job). The service startup script rebuilds the Rust bindings whenever the last commit touching rust/ or the root Cargo inputs moves. The workspace patches `libp2p-gossipsub` to the pinned source in `rust/vendor/libp2p-gossipsub/`; keep its provenance and focused subscription-reannouncement tests with the backport. It patches `zenoh-link-tls` the same way, to `rust/vendor/zenoh-link-tls/` (1.9.0 plus upstream's fix, which no Zenoh release through 1.10.2 has): the released TLS link returns from a write without flushing, so the end of a large data-plane message can wait 2.5 s for the next keep-alive. Remove that pin only when the workspace moves to a Zenoh release containing the fix, and keep its flush test's behavior covered. CI also runs its complete library unit suite using its own frozen development lock; the Core workspace lock continues to own production dependency resolution. CI also extracts the real Maturin source archive and checks its production lock, exact backport source and root typing stub with `scripts/check_bindings_sdist.py`. The bindings source archive explicitly elevates its `.pyi` beside the relocated `pyproject.toml`, so rebuilding the archive retains PEP 561 wheel typing. Keep the direct path dependency/alias: registry overrides alone are not collected into the source archive. The reserved upstream `Cargo.toml.orig` stays in Git and is excluded only from repackaging. Announcements repeat on additional connections and on close-with-remaining so a dying handler cannot permanently take a peer's subscription knowledge with it.

The main pipeline (`.github/workflows/pipeline.yml`) runs on pushes to `main`,
`dev`, `staging` and `release/**`, and on pull requests into those branches and
`initiative/**`. A release branch cut from `dev` therefore gets the same full
run for every fix PR and merge while `dev` keeps taking features.

The full Python CI job runs on macOS in four parts at the same time.
`src/skulk/tests/pytest_shard.py` puts every test file in exactly one part, so a new test
file needs no list; tests must not depend on another file having run first. The
compiled Rust bindings are reused only while every file under `rust/` and the root
Cargo inputs are unchanged. A separate lightweight Linux job runs
`src/skulk/utils/tests/test_directory_publication.py` with Python 3.13 and pytest
only, without project conftests or runtime dependencies. It exercises the Linux
`renameat2(RENAME_NOREPLACE)` path, existing-entry refusal and pinned-parent
publication. Keep both native publication APIs covered when changing this helper.

The dashboard browser-test job uses the digest-pinned official Playwright
1.58.2 Noble container on `ubuntu-24.04`. It includes matching browser binaries
and system libraries, avoiding per-run apt provisioning after repeated mirror
DNS failures. Update the image version/digest and locked Playwright together;
the job verifies their version agreement before running the full browser suite.
Validate the complete browser suite before changing this environment.

## Architecture

### Node Composition

Local control delivery retains admitted producer sequences until the master's
echo or authenticated consumption receipt, with count/byte bounds, one queued
event per producer, capped backoff and
bounded retry batches. `LOCAL_EVENTS` has rendezvous admission and a one-packet
egress loop; a master's own local events bypass peer egress. Pending connectivity
readings coalesce, then re-enroll after snapshot replacement or self-timeout.

Worker info ingress forwards heartbeats and resource telemetry independently of
ordered-control admission. A separate owned publisher drains one latest queued
value per typed connectivity/info kind; a full reliable outbox cannot stall that
telemetry consumer or create an unbounded FIFO of changed connectivity readings.
Snapshot replacement and self-timeout invalidate queued, pending and confirmed
control readings. Normal input closure drains offered values; worker shutdown
cancels its blocked publisher.


Self-master control admission bypasses the serialized topic loop before queueing,
including after promotion while an earlier follower publication is blocked. The
master also reports newly consumed prefixes directly to its local EventRouter
after the whole ordered batch has applied/persisted. That in-process retirement
performs no peer send, so blocked remote receipt replies cannot strand local
skipped events. Remote receipts retain their authenticated retry path.
Local producers reject encoded frames above the conservative 8-MiB transport
budget (4 KiB reserved for framing and envelope growth) before enqueueing or
allocating a source sequence. The producer receives an explicit size error;
cloned handles retain the guard. Retention never waits for an untransmittable
frame to obtain an acknowledgement.

`LOCAL_EVENT_RECEIPTS` is an ephemeral control topic for retry-time cumulative
consumption probes. Only authenticated session-master responses can release the
requesting node's retained source prefix. The master advances that prefix after
applying/persisting the whole ordered batch, including skipped stale task events;
receipts themselves never enter State or the event log. Each authenticated reply
also retains a monotonic global replay target, even after its local source was
retired. An independent bounded-backoff task retries from the current global
cursor until that target is reached, surviving lost requests and missing final
replay frames without depending on local outbox activity, while those events
remain in the master's retained log. Local self-master probes short-circuit peer
egress. Origin-aware receipt subscriptions coalesce by transport origin,
requester, source, session and request/response kind. Responses preserve the
highest acknowledged prefix and highest global head independently, so a delayed
older reply cannot erase replay work after outbox retirement. Requests retain
latest metadata. Each subscription holds at most 256 frames of 4 KiB each (at most 1 MiB encoded); oversized metadata is not admitted.
Admission never blocks the shared network receive loop. A full queue evicts its
oldest disposable metadata, which ordinary idempotent retry repairs.

A same-session cursor older than the compacted master tail is a separate recovery
limit: existing replay clamps to the retained range and does not acquire another
snapshot for a running follower. This bounded local-delivery path does not add
live snapshot recovery. Complete the documented same-build fleet deployment
before resuming workloads.

GGUF hybrid cache admission uses `ModelCard.gguf_cache_geometry` from the exact
artifact header. Qwen3.5 scalar metadata separates attention, recurrent and NextN
layers; recurrent FP32 buffers scale with slots and speculative rollback rows.
NodeResources advertises `llama_server_settings`, placement stamps them on shards,
and the runner refuses changed local settings before spawning. Registry geometry
is explicitly derived from the separately signed `v1/gguf-metadata.json` target,
bound to the catalog snapshot, signed role version and exact artifact. Canonical
cards remain unchanged for older clients. Runtime cards retain the header evidence
in `registry_gguf_metadata`; it participates in the full-card approval digest.

Qwen 4 (`qwen4exp`, llama.cpp b12977 and later) has its own mapping,
`qwen4exp_cache_geometry`: sparse-attention layers add one indexer key row to
`key_width`, linear-attention layers keep the Qwen3.5 state widths, and the
n-gram embedding history is `extra_state_width`. Its MTP head is a separate
served draft file in the same repository (`served_spec_draft_file`, listed in
the card's bundle), so `nextn_layers` may sit on top of `n_layers` when a card
names that file. The layout needs the decoded
layer vector and indexer fields, which the signed v1 header evidence cannot
hold (released clients reject unknown fields there), so a signed Qwen 4 card
declares `gguf_cache_geometry` and unresolvable evidence must not erase it;
Skulk's own header reader resolves the layout for cards added from Hugging
Face. The family is matched by model id (`_is_qwen4_family`): its template
accepts the efforts `low`, `high` and `xhigh` only
(`reasoning_effort_levels`; requests map on with `accepted_reasoning_effort`
at API resolution and again in the served runners), it keeps earlier turns'
reasoning (`preserve_reasoning_history`, which makes the `llama_server` runner
pass `--reasoning-preserve` in place of the default
`--no-reasoning-preserve`), and it is kept off the in-process `llama_cpp`
binding. Cards can set both for any model with `reasoning.effort_levels` and
`reasoning.preserve_in_history`.

A third of the Qwen 4 GGUF is one lookup table (the n-gram embeddings). A card
names such weights with `runtime.served_lazy_weight_bytes`; the `llama_server`
runner then passes `--lazy-mode on` (llama.cpp's `auto` keeps the table in
memory on a GPU backend that cannot map files) and `lazy_weight_bytes` in
`memory_estimate.py` leaves those bytes out of resident weights. The saving
is keyed on the shard's resolved backend being a `llama_server` lane, so the
planner (`filter_cycles_by_memory`), the worker guard
(`estimate_shard_footprint`) and the API precheck agree and count the whole
file anywhere the flag is not passed. Keep the flag and the discount together.
llama-server's own prompt cache (`--cache-ram`, default 8,192 MiB of host
memory) is not passed or counted for any `llama_server` model.

Exact non-RPC placements resolve omitted backends from advertised compatible
engines before memory admission; restored unstamped GPU-host shards reserve
conservatively. Exact and quick-launch master refusals retain correlated instance
failure history after an API acknowledgement.

Discrete-GPU placement combines observed free memory with committed concrete-shard
weights, overhead, and stamped context-window reservations. Master-local creation
reservations bridge the asynchronous event-indexing gap; indexed state owns them
thereafter. API previews, normal/exact admission, repair, and steward paths use the
same budget. Exact-create admission failure retains instance failure history.
RPC runtime-selected partitions remain observation-only; UMA rules are unchanged.
A single Skulk `Node` (src/skulk/main.py) runs multiple components:
- **Router**: libp2p-based pub/sub messaging via Rust bindings (`skulk_pyo3_bindings`). `TELEMETRY` uses bounded latest-value admission, a one-packet Python egress queue, and its own gossipsub protocol/handler queues; `ELECTION_MESSAGES` has a separate Python egress queue and isolated protocol/handler queues. `AUTHORITY_MESSAGES` has bounded producer admission plus a distinct bounded Python egress queue and carries only signed public consensus metadata on the default authenticated gossipsub behavior. Ordinary Python control backlog cannot queue ahead of election or authority traffic, and telemetry pressure cannot consume election capacity. Election alone carries a temporary legacy-protocol copy. Peer discovery tries all mDNS addresses once, then slows link-local retries to one minute after another path connects; socket liveness requires three consecutive five-second ping failures. Live authenticated libp2p sessions are also recorded as `session=True` topology edges (refcounted per peer, seeded across worker recreation), keeping NAT'd/proxied remote members visible and placeable; placement host selection skips session edges, and advertised addresses that fail three consecutive probe sweeps back off to every sixth sweep while no-longer-advertised addresses still delete their edges (#662). Telemetry publishes that reach no subscribed peers are counted (`noPeerPublishes` in `GET /v1/diagnostics/telemetry`) and, sustained on a connected node, warn that the node will be invisible to membership (#660). The Rust publisher also emits a counts-only subscriber snapshot after 30 seconds of repeated no-peer failures with authenticated connections, limited to once per minute: connected peers, known telemetry peers and negotiated protocol counts, topic subscribers, mesh peers and local subscription state. This uses normal warning logging without raw packets or peer identifiers; standalone nodes stay quiet.
- **Worker**: Handles inference tasks, downloads models, manages runner processes.
  Election replacement cancels and joins its complete run, including queued or
  off-loop startup before its task group exists; native cleanup finishes before
  the replacement takes over. Every retired Worker closes its owned receivers,
  even if their ingress tasks never started, so stale rendezvous subscriptions
  cannot block the replacement or the API's directed audio-source handshake.
- **Master**: Coordinates cluster state, places model instances across nodes; retained event-log replay is coalesced onto one asynchronously paced worker, and sustained idle-state event-log growth emits an operator warning
- **Election**: Bully algorithm for master election, carried on the isolated election gossipsub behavior with duplicate candidate suppression during protocol migration. Better same-round proposals arriving after the local timeout correct the completed result using the original vote ordering. Connected nodes republish that immutable winning vote every five seconds to repair lost startup broadcasts, with a fixed receive deadline so incoming traffic cannot starve repair. The timer starts no campaign, changes no clock/seniority and suppresses older results while a new round runs; peerless nodes stay quiet and receiver closure ends repair. A management-participation node (`--no-worker` or `SKULK_NODE_PARTICIPATION=management`; Windows nodes default to `full` and are ordinary candidates) is a last-resort candidate (`is_master_candidate` in `main.py`, `LAST_RESORT_SENIORITY_FLOOR` in `shared/election.py`): it loses to every ordinary candidate, because a new master's `skulk.yaml` replaces every follower's, and gains seniority only inside its own band; `--force-master` overrides.
- **API**: FastAPI server for OpenAI-compatible chat completions. The scoped `/v1/instances/{instance_id}/chat/completions` extension requires `allowed_node_install_ids`, checks every assigned rank's persistent identity, and uses the existing exact-target command path without replica fallback; no placement authority is granted.
- **Operator identity/authority foundation**: stable per-host and cluster
  identities, deterministic Ed25519 quorum certification, two-phase
  crash-fault vote collection and recovery, a public consensus SQLite log, and
  an encrypted local compare-and-set journal under `src/skulk/operator/`. It
  keeps keys, credentials, authority membership, and journal contents separate
  from event-sourced `State`, telemetry, diagnostics, and the public event log.
  The non-secret per-host `node_install_id` alone is published with existing
  static node telemetry, projected through canonical `/state`, and resolved by
  `/admin/restart` to the current live runtime node. Restart recovery reverifies the complete certificate and
  membership chain from immutable bootstrap anchors. The encrypted journal
  requires an injected external data-key provider. The v1 designated gateway
  uses a protected local-file provider and `skulk operator pair` to create a
  legacy five-minute QR capability. Explicit duration or pairing-limit flags
  create a reusable version-three invitation bounded to 90 days, twenty
  successful pairings, ten live attempts, and one hundred total attempts. Each
  scan receives an independent five-minute challenge record, and host-only
  commands list or revoke invitations without exposing bearer material. A
  cluster allows at most five active paired devices (not revoked, refresh
  unexpired), enforced inside the exchange's journal compare-and-set; at the
  cap, creation and scans are refused (409) until a device is revoked
  (dashboard, `skulk operator devices revoke`, or the device API). The
  node-local dashboard can create, list, and revoke the same invitation
  records under Settings; its bearer response is no-store and kept in mounted
  component memory for five minutes. Management requires a same-origin
  dashboard connection to the configured gateway over loopback or a socket
  peer verified by the local Tailscale authority; ordinary LAN and unverified
  CGNAT peers, forwarded requests, and the public relay are rejected with
  actionable recovery guidance. The relay authorization wrapper
  denies this management prefix even to scoped devices. A relay-configured gateway includes app-role
  carrier and pinned inner-TLS bootstrap material in the version-two QR while
  retaining `--exchange-url` as a direct fallback. Relay packages use bounded,
  zlib-compressed compact JSON so terminal QRs remain scannable; the API exposes only
  device-key challenge and exchange before authentication, returning one-time opaque access/refresh
  credentials while persisting encrypted state and token digests. Refresh
  rotates both credentials, bearer validation enforces canonical scopes, and
  authorized devices can list or revoke credential-free device projections.
  `skulk operator pair` on a gateway without a route self-registers one
  (`relay_registration.py`, origin from `connectivity.relay` or the build
  default): the node generates its key, epoch, and carrier credentials and the
  relay receives only the key ID and credential digests. Relay ingress follows
  the stored route at runtime (`OperatorRemoteAccessSupervisor`), so register,
  `forget-relay`, and route replacement need no restart. The dashboard's
  **Pair a phone** registers through dashboard-only `/v1/auth/remote-pairing`
  (`RemotePairingController`), and the node holding the route advertises a
  `NodePairingGateway` telemetry reading (withdrawals repeat about once a
  minute) so other nodes say where pairing is managed; `skulk operator pair`
  asks its local node and refuses a second gateway too.
  `skulk operator configure-relay` persists one generated paired-WebSocket
  route and creates a protected pinned TLS identity. Version-one documents keep
  the bounded warm gateway lane pool. Explicit version-two documents instead
  store a delegated P-256 authority in the encrypted journal; Skulk durably
  advances connector generations, maintains one signed SKRL control socket and
  lease, and opens one independent data WebSocket per relay request. Both modes
  bridge opaque inner-TLS bytes to the same separate loopback listener serving
  the canonical FastAPI app behind scoped bearer validation; the app URL, QR
  material, and ordinary dashboard/API listener remain unchanged. Version two
  is opt-in source integration, not production scale or rollout qualification.
  `bench/operator_workload_fixture.py` is a separate loopback synthetic API
  fixture using this gateway/auth code without constructing a Node. It pins
  the relay digest, generates temporary protected authority/QR files, and has
  an independent expiry/parent-EOF watchdog. The companion source-pinned app
  schema validator is not physical-device or capacity evidence. See
  `website/docs/operator-workload-fixture.md` for test and privacy boundaries.
  Its separate programmatic public-rehearsal ingress requires a run-bound WSS
  hostname and one-hour lease; the injected controller must enforce bounds,
  independent expiry and verified cleanup. Neither CLI enables public ingress.
  Public-only route startup allows at most 120 seconds, capped by the remaining
  fixture lease; the controller checks public readiness before showing pairing.
  `bench/observe_operator_workload.py` adds bounded gateway TCP/ASGI metadata
  observation into a digest-pinned aggregate recorder subprocess. It exports
  no raw trace/content, and rejects incomplete flows or queue overflow. Its
  gateway-boundary evidence remains unattested, not released-device capacity.
  A dormant bounded service
  can drive one caller-selected proposal with deadlines, retries, accepted-value
  recovery, local durable commit, and catch-up broadcast; it is not started by
  `Node`. Authority leader selection, secret payload replication, OS key
  wrapping, automatic gateway failover, and gateway fencing remain later slices.

### Node Facts & capability derivation (#614)
Detection creates capability; configuration overrides it; disagreement is
always loud. One probe pass per process (`src/skulk/facts/`) gathers a typed
`NodeFacts` record (all observed GPUs across vendors, importable deps, engine
binaries plus their `--list-devices` report, raw `SKULK_*` declarations); a
pure derivation turns it into the advertised backend tags plus
`CapabilityConflict` entries (`gpu_serving_disabled`, `gpu_detection_degraded`,
`invalid_engine_binary`, `backend_override_conflict`) that ride
`NodeResources.capability_conflicts` into `nodeHealth` and the dashboard.
`probe_node_backends()` is a thin delegate over the cached snapshot; nobody
probes ad hoc. `skulk doctor [--fix|--json]` (`src/skulk/doctor/`) runs the
check registry on demand; `website/docs/node-doctor.md` is GENERATED from the
registry by `scripts/generate_doctor_docs.py` (rerun after registry changes).
On Linux, `src/skulk/provisioning/` fetches the pinned, checksum-verified
upstream llama-server build on demand (Vulkan for visible GPUs, CPU
otherwise; no upstream Linux CUDA prebuilt exists; the CUDA lane is the
Foxlight wheel, auto-installed on demand for NVIDIA nodes, #661, and for the
running user when the runtime is read-only or lacks uv, as the OS packages
are); on Windows (`win32`) it fetches the pinned upstream `.zip` build
(`WINDOWS_LLAMA_SERVER_ARTIFACTS`: CUDA + `cudart` on NVIDIA, Vulkan on
AMD/Intel/fallback, CPU otherwise, probing GPU variants via `--list-devices`
before falling down the chain) with passive DXGI + NVML GPU inventory
(`utils/info_gatherer/windows_gpu.py`) and kill-on-close Win32 Job Object
server supervision (`worker/runner/_windows_job.py`); on Apple Silicon macOS it
fetches the pinned upstream Metal build, whose `llama_server-metal` lane serves
only GGUF embedding cards (`_EMBEDDING_ONLY_LANES`; MLX keeps chat), runs under
the shared parent watchdog (no PDEATHSIG on macOS), and is admitted against
unified memory; `SKULK_LLAMA_SERVER_BIN` overrides, `SKULK_NO_ENGINE_AUTOPROVISION=1` opts out. The CUDA engine also ships as x86_64 and aarch64 variants of the pip wheel
`skulk-llama-server-cuda` (packaging/, built by
`.github/workflows/engine-wheel.yml`), which outranks
tarball provisioning on NVIDIA nodes. Engine wheels publish to the Foxlight
PEP 503 index on Cloudflare R2 (`wheels.foxlight.ai`, source of
truth; `scripts/publish_wheel_index.py`; CUDA wheel exceeds PyPI's size
limit). Every `publish-index` job (and the read-only `wheel-index-check`
workflow) takes the index keys from the `wheel-index` GitHub environment,
which admits only `dev`, `main`, `initiative/*` and `release/*`: a publish
dispatched from a feature or fix branch is refused, so merge or move to an
initiative branch first. The R2 index is the sole channel for new wheel versions: the Vulkan
PyPI mirror was retired 2026-08-30 and existing PyPI versions stay up
unchanged. Skulk's Python forks (mflux, mlx-lm) ship there too:
`.github/workflows/fork-wheel.yml` builds each pinned fork commit as an
`<upstream>.postN` wheel, and pyproject installs them from that explicit
index, never as git sources (a git source made every fresh install fetch
the fork's whole history, about 177 MB for mflux). The Rust bindings
(`skulk_pyo3_bindings`) have a Windows wheel lane,
`.github/workflows/bindings-wheel.yml`: it builds the `win_amd64` CPython 3.13
wheel on pull requests and `dev` pushes that touch `rust/**`, the workspace
manifests or the workflow, checks the wheel's name, then installs it and starts
the swarm on an isolated `SKULK_LIBP2P_NAMESPACE`. Its `linux-source-build`
job builds the bindings from source as `uv sync` does on Linux amd64 and
arm64, inside a bare `ubuntu:24.04` container holding only what `install.sh`
installs (no CMake or clang, which the aws-lc-rs TLS provider could otherwise
hide behind), starts the swarm, and runs the Zenoh TLS link's hybrid
handshake tests on arm64. The same run rehearses
signing: a certificate made on the runner and trusted by nobody signs the
library, the signature check must refuse it, and the wheel rebuilt around the
signed library must install and start the swarm. Signing never builds:
Windows can refuse to load an unsigned library (Smart App Control does), so a
manual dispatch with `sign=true`, `sign_run_id` and `sign_sha256` signs the
library of an earlier run's wheel as FoxlightAI Inc. with Azure Artifact
Signing, in the `windows-signing` environment (reviewer required, release
branches only, GitHub OIDC, no stored secret). `scripts/sign_bindings_wheel.py`
holds the checks: Windows must call the signature valid and timestamped, the
signed library must be the tested library plus a signature and nothing else,
every other file must be unchanged, and only the library's `RECORD` row
changes. The job installs the signed wheel, starts the swarm and prints the
new SHA-256. Publication never builds or signs: a manual dispatch with
`publish=true`, `publish_run_id` and `publish_sha256` promotes the wheel of an
earlier successful signing run (or, with `publish_unsigned=true`, the unsigned
wheel of a build run). For both dispatches the named run must be a successful
dispatch or push run whose `rust/`, `Cargo.toml`, `Cargo.lock`, workflow file
and two scripts (`sign_bindings_wheel.py`, `smoke_bindings_wheel.py`) are
identical to the dispatched ref's, so a run of a changed workflow cannot
supply a wheel; and the wheel must have the given SHA-256 (each run
prints it in its summary). The command line runs all three
steps against any branch that carries the workflow file
(`gh workflow run bindings-wheel.yml --ref <branch>` to build a candidate, then
the same with `-f sign=true -f sign_run_id=<run> -f sign_sha256=<sha256>`, then
with `-f publish=true -f publish_run_id=<signing run> -f publish_sha256=<sha256>`), provided
the workflow has already run once on some branch (its pull-request or push
trigger registers it with GitHub); only the website's Run button needs the
file on the default branch. 0.2.13 is the first signed wheel (published
2026-11-28, built on a `release/bindings-*` branch, which the environment also
admits so that the wheel can be published before the bump merges); 0.2.12 and
earlier are unsigned. The index is
append-only, so republishing needs a bindings version bump. A Windows install takes the bindings from
that index (pyproject pins the version for `win32`); macOS and Linux still build
them from `rust/`. Every Skulk build of `llama-server` (the engine wheels, the
CUDA pod image and both `install-deps.sh` scripts) passes
`LLAMA_USE_PREBUILT_UI=OFF`: llama.cpp otherwise downloads its built-in chat
page at build time, choosing the bundle by commit count, which is wrong on a
shallow clone and made builds depend on upstream's newest bundle. Skulk calls
only the server's API on 127.0.0.1 and never serves that page. The CUDA wheel builds with
`GGML_CUDA_NO_VMM=ON`: GPU-less CI cannot satisfy the driver API's transitive
libcuda.so.1 link (stubs ship only libcuda.so), so never reintroduce
driver-API-dependent flags to that build. The aarch64 lane uses CUDA 12.9 and
targets compute capability 12.1 for Grace Blackwell/GB10; provisioning admits
that first ARM64 payload only on exact `sm_121` hardware. Supervised startup
detects an installed CUDA or Vulkan engine distribution before syncing and uses
`uv sync --inexact` so the installer-managed wheel survives routine restarts.
ADVANCING THE ENGINE PIN IS A
CHECKLIST (architecture-reference.md "Engine pin advancement"): bump pin +
re-record checksums + bump wheel version + republish + fresh-box gauntlet;
never advance casually. `install.sh` is the one-command fresh-box installer
(thin; intelligence lives in doctor); it builds the dashboard with the required
`nodejs-wheel-binaries` runtime (compatible system Node.js fallback), and only
`--headless` may intentionally omit it. nvidia-ml-py is a HARD Linux
dependency: nothing optional may be load-bearing.

### Inference engines

The `audio_cpp` music backend uses a separately installed, pinned audio.cpp
v0.8.2 server package, absent from Skulk's base environment. Node Facts probe
its source revision and actual devices before advertising any compute lane.

Startup rehydrates previously verified CPU, Vulkan, and CUDA cached packages
without a download. `SKULK_AUDIO_CPP_BIN`, `SKULK_AUDIO_CPP_VULKAN_BIN`, and
`SKULK_AUDIO_CPP_CUDA_BIN` name separate executables, so preparing one compute
variant cannot replace an in-use build from another.
The cache retains and rehashes the pinned wheel, then compares extracted runtime
files with its archive members. Upstream's short revision output is accepted
only for that verified wheel; standalone overrides need the full pinned revision.
Standalone binary overrides may use `SKULK_AUDIO_CPP_SPECS_DIR`; facts and the
runner require both pinned model specs before readiness or load.

CPU music inference uses `os.process_cpu_count()` to respect CPU affinity,
reserves one usable core when possible, and caps inference at eight threads.
This upstream setting controls ggml math; per-instance admission remains one
active generation. Accelerator settings remain one thread.
`estimate_music_workspace` reserves 10 GiB beyond ACE-Step's weight estimate
for its CPU working buffers. API admission, ordinary/exact placement and the
worker load guard use the same reserve. CUDA/Vulkan generation reserves 10 GiB
for ACE-Step or 2 GiB for MiniMax beyond weight/runtime overhead; MiniMax Metal
reserves 5 GiB. These cover measured generation peaks. API admission, placement,
committed capacity and the load guard share those estimates; unqualified model
lanes retain their existing estimates.

`NodeResources.engine_builds` hashes the executable for each concrete lane.
`TextToMusic` is the sole
task on a GGUF music card. The cards have
their own `[music]` section and declare compatible audio.cpp engine requirements;
representative signed qualification is evidence, not hardware eligibility. The
`audio-cpp-engine-wheel` workflow builds the CPU-capable package for Apple
Silicon macOS, Linux amd64/arm64, and Windows amd64 (`win_amd64`), plus separate
Linux amd64 and Windows amd64 Vulkan packages and Linux amd64/arm64 and Windows
amd64 CUDA packages from the pinned source (with transitive CUDA runtime/cuBLAS/
cuFFT/cuRAND DLLs bundled inside `lib/` on Windows and verified with the toolkit
removed from `PATH`). To promote already tested
artifacts without rebuilding, the workflow accepts `publish_run_id` and
`publish_sha256`: a one-entry JSON filename-to-digest map for the selected GPU
wheel, or a map for the complete four-platform CPU/Metal set, the three-platform
POSIX CPU/Metal set, or Windows `win_amd64` CPU alone at one version.
A plain GPU digest is accepted only when the source run contains one GPU wheel.
The verifier rejects missing, ambiguous, mixed-version, or digest-mismatched
selections before attestation checks and publishes only verified paths.
`PrepareAudioCpp` carries the
selected package variant; the API chooses a compatible CUDA, Vulkan or CPU
package from actual node facts and runtime availability. Representative signed
qualification remains reporting evidence. An explicit primary-binary override may probe as CUDA
or ROCm; exact instance creation filters preparation to the requested compute
lane. A standalone primary Vulkan override remains eligible when its pinned
revision, specs, and device probe pass. AMD sysfs PCI IDs produce stable
chip-class identifiers
(`amd:pci-1002-1586` on Strix Halo) for observations and real package requirements.
Music model weights are separate immutable downloads. Managed CUDA wheels target
SM 8.9 on amd64 and GB10 SM 12.1 on arm64. Preparation requires the platform's
verified executable identity and its actual compiled compute class, plus one
observed NVIDIA device with that class. Mixed GPU vendors, unknown classes, and multiple NVIDIA
devices are rejected because the runner cannot yet bind execution and memory
admission to a selected physical device. An operator-provided primary
CUDA binary uses its own observed identity and runtime probe through preparation. If a dedicated
CUDA wheel is already cached, set `SKULK_AUDIO_CPP_CUDA_BIN` to the operator
binary as well: startup cache rehydration can otherwise prefer that managed
build over a primary-only override.
CUDA 12 runtime, cuBLAS, NCCL, and NVIDIA driver libraries
must be on the host loader path; the binary probe reports missing libraries
before advertising the lane. Managed package compatibility still requires its
actual compiled compute class after cache restore; CPU preparation does not
reuse the dedicated CUDA wheel as a primary override.
The bare `audio_cpp` tag reports availability; engine requirements and runner
placement select a concrete compute lane so memory and device choice agree.
Runner Metal memory diagnostics and shutdown cleanup are inert outside macOS;
Linux music runners do not import an unused MLX extension during teardown.
Music mounting uses targeted `PrepareAudioCpp` even for a package already
observed ready, and indexed `AudioCppPreparationRequested`/
`AudioCppPreparationCompleted` events. The worker verifies the package and
publishes fresh `NodeResources` (including host architecture); the successful
completion also carries those verified facts, which the master applies before
broadcasting success. The API reads that ordered snapshot instead of waiting
for telemetry and uses it in the request-local placement dry-run and subsequent
`PlaceInstance` or `CreateInstance` command. The master overlays the verified
resources while handling that command so delayed telemetry cannot undo the
preparation barrier. The API dry-run and master require the prepared node for
ordinary music placement. Placement
stamps the exact engine build on music shards; the runner rehashes and probes
the executable and selected lane before every sidecar start. Linux uses a parent-death signal, macOS uses a detached watchdog, and Windows
uses a kill-on-close Win32 Job Object plus `SYNCHRONIZE` parent supervision to
end the server when its runner disappears. CUDA, ROCm, and
Vulkan audio.cpp lanes admit against GPU memory in API preflight and placement;
Metal and CPU use system RAM.
On GB10, NVML may not report memory even when CUDA is available. The NVIDIA
collector then reads CUDA free and total bytes; placement bounds that shared
CPU/GPU pool by live host RAM, 16 GB of OS headroom, and a committed ceiling of
total RAM less the same 16 GB (`gb10_working_set_ceiling`), not the Apple 75%
fraction. `reserve_system_ram_usage(gb10_nodes=...)` keeps that ceiling for admission (CPU
lanes read it directly); the GPU pool is derived from a second call with
`gb10_pool_input=True`, so the pool charges the headroom only once.
Comfy placements honor a card's `runtime.video_memory_budget_bytes` like
`mlx_video-metal` does. A failed CUDA query leaves GPU capacity unmeasured.
Metal and CPU use system RAM. Preparation and exact music placement check the
full estimated footprint against the corresponding memory pool and reject RPC shaped and
multi-runner instances. The exact API route skips its generic RAM-only
precheck for music. `MusicGeneration` tasks
produce a bounded `MusicChunk` manifest, while WAV bytes use `OUTPUT_MEDIA`
purpose `music` and a separate node-local 24-hour store. The music API exposes
asynchronous `/v1/music` jobs with cancellation and content retrieval.
The runner restores a stopped sidecar after request failures before releasing
the serial permit to another admitted job.
Generic `/v1/cancel/{command_id}` also uses music-specific cancellation and
output cleanup. An ordered terminal task starts a short terminal-frame
deadline, so a dropped `MusicChunk` cannot retain an active job indefinitely.

The initiative-only source-separation native boundary is separate:
`shared/types/audio_separation.py` validates bounded source WAVs, a complete
aligned four-stem manifest and private job/result records.
`stem_from_wav` independently measures PCM24 stereo output geometry, full-file
digest and encoded peak without native dependencies. The process supervisor
compares every measured fact, including peak, with the declared stem manifest.
Large validation scans belong off the API event loop; partial content still
requires complete-set settlement before exposure.
`api/separation_jobs.py` owns a separate bounded metadata index: four active and
64 retained jobs, with a 1 MiB on-disk ceiling. A complete receipt requires the
authoritative worker/source manifest, successful render termination and all four
verified local artifacts. Content callers must gate reads on completed status;
the internal candidate manifest is not a public result. A lifetime file fence
prevents overlapping owners; uncertain writes fence the index until reopened.
Restart fails incomplete jobs; unexpired complete receipts are not evicted to
admit another job. The new private `api/separation_media.py` owns all four WAV
roles with independent closed-file verification, sync and complete-only adoption
after restart. All roles share outstanding unwritten filesystem promises and
one safety reserve; written bytes are not charged twice. Failed first-time
initialization removes only its new empty directories before releasing ownership,
so retry repeats every required new-root sync. File, job-directory,
role-directory and newly created storage-root links are synced before receipts.
Committed-but-incomplete sets retain their active-job slot until every role
commits or the set is deleted. Partial sets never become content; cleanup removes
only API copies.
Existing video/music handlers ignore the four new separation output purposes.
The initiative's `api/separation_api.py` now connects the six authenticated
create/list/retrieve/content/cancel/delete routes under `/v1/audio/separations`
to normal command/DATA routing and addressed source/results. Use the existing
strict `api/types/separation.py` projections; no duplicate public job schema.
Original upload: four handlers, closed metadata+file, 64 MiB/120 seconds,
three-minute transfer deadline and spool cleanup on cancellation. Content:
complete four-file set only, 2 GiB/64 records, 24-hour retention and eight
leased downloads that survive concurrent deletion. Interrupted jobs fail on
reopen; no automatic replay. Normal installed acceptance remains required.

The separation foundation adds frozen `AudioSeparation` command/task variants
and `SeparationChunk` metadata. The master admits one job per actually ready,
complete single-host rank-zero separator. Master-local reservations span consecutive
commands until indexed task creation applies, when State takes over admission.
Both placement entries require live verified native backend/build resources,
then stamp `separation_policy`; the worker rejects policy drift before load.
`shared/models/separation_runtime.py` owns exact tensor/constructor matching and
the actual FP32/two-thread/7.8-second/120-second workload estimate, including
source/result buffers and native workspace, with a 3 GiB reference floor.
CPU admission uses system RAM even on discrete-GPU hosts. Native assignments
represent the complete workload directly; text-layer construction cannot switch
that admitted CPU workload back to an unrelated exhausted VRAM pool. These are runtime
requirements, never a tested-hardware permission list. The immutable inventory
pins CPU packages for all three targets; Mac can explicitly probe MPS. CUDA/ROCm
need separate real dependency/memory profiles. No engine readiness, worker
preparation or mounted runner is activated by these components. Every isolated
participant must be upgraded before new replicated execution variants are used;
record a separate production reader transition before promotion.

`provisioning/demucs_manager.py` owns fixed-package, actual-host preparation and
private exact runtime lookup for the worker lifetime. Read-only inventory never
installs; revalidation/shutdown withdraw library observations. The bounded async
`worker/demucs_preparation.py` owner joins cancelled work before cache close,
charges shared-executor waiting to the absolute request deadline, and retains
failed cleanup. `worker/runner/demucs/model.py` binds complete rank-zero
placement, prepared build/device/policy and staged loader root to a real resident;
source WAV facts are rechecked before inference and paths remain private.
`worker/separation_sources.py` retains up to four private original copies,
including verified waiting inputs; hash/WAV checks precede acknowledgement and
failed deletion retains its slot/fence. Prior/unknown root entries still consume
the four-copy bound after restart; preserve them until startup proves ownership
and reader drain for reconciliation. Overfull roots refuse boundedly. Receivers still must correlate live
State/owner/placement. Drain resident readers before closing input ownership.
No event/resource/bootstrap/transport/HTTP activation is registered here.

`worker/separation_input.py` owns the isolated original-input handshake on
`VISION_MEDIA`'s explicit `separation_source` role. Only this role supports the
new `requested` frame. The worker resolves its actual complete local task before
requesting a raw WAV from the owning API; packet metadata cannot admit a task.
Independent verification plus fresh live-task correlation precedes ACK and the
planning readiness gate. Four slots,180-second transfer budget,two-second request
retry until open and bounded sends apply. Coroutine cancellation joins file work.
Native readers must drain before source release; late duplicate/cancel frames
cannot delete a source in use. The component registers no receiver/runner/HTTP
activation; existing vision/reference handling explicitly ignores the raw role.
Upgrade participating media readers first. Bytes and paths never enter State.

`worker/runner/demucs/runner.py` adapts an injected, already validated resident
model to the shared bounded dispatcher: one active separation, four queued,
explicit load/warmup before Ready, and metadata-only complete output chunks.
Cancellation drains native work; reload/liveness failures withdraw readiness,
including when the final queued task is cancelled. A verified completed render
is not retroactively failed if the next model lifetime cannot reload. Shutdown
cancels reload as well as inference. Bootstrap and addressed output ownership
remain separate activation work; constructing this adapter starts no model.

The initiative Worker lazily admits source custody from actual local tasks and
routes raw source packets to the acknowledged-input planner gate. Background
exact-runtime revalidation supplies a private bootstrap context; weights resolve
only at LoadModel. Separator resolution passes the exact card to the shared
resolver, which can authenticate a contained canonical Store-index location
when staging is disabled; bundle-qualified names do not require a copied alias.
The Worker applies that lookup at its Store-direct separator preflight before
dispatch. Default/staging fallbacks with an expected signed card repeat the
same installed-identity check; a stale fallback cannot undo a search refusal.
Index hints default off and exact loaders explicitly opt in. Both coordinator
completion probes and the Worker shortcut permit canonical separator reuse only
with staging disabled, including cached use without network access. Coordinator policy comes
from its actual downloader; staged/cardless consumers cannot skip transfer.
Startup-completion candidates must also be loader-discoverable or use that
Store-direct policy; byte completeness alone cannot bypass staging.
Deleted aliases, mismatched installed cards and paths outside the Store do not
gain eligibility from the index. Recovered unowned native jobs fail without automatic replay.
Store-owned paths are read-only in discovery/completion; download deletion
independently permits only the default model directory and its descendants or an actual downloader
node-cache descendant even for an older writable status. Local Store ownership
always overrides cache classification; shared/external roots stay protected on
non-Store workers. Canonical removal belongs to the Store lifecycle;
default/staged cache deletion remains available.
`worker/separation_output.py` retains four result sets through bounded verification,
OUTPUT_MEDIA delivery, exact reverse ACKs and joined sender/file cleanup.
Each role waits for its own ACK before the next role is emitted.
API reverse control uses independent bounded tasks (four role ACKs and one
cancellation drain per admitted job, four job slots retained through sender
join); completed output requires admitted role ACKs. The production separation
sender propagates channel failures and caller deadlines instead of suppressing
failed admission. This prevents another
command's forward frame blocking the media consumer's ACK. Completion
replays pass the same DATA-manifest verification before ACK;
recording receipts retries settlement even if earlier control tasks have drained.
Output subscriptions filter API forward frames and Worker reverse control before their
zero-buffer queues; ignored self-echoes cannot block an in-progress ACK sender.
Sources remain reserved through result settlement and actual reader drain; shutdown
releases service ownership without deleting potentially live originals. HTTP
receiving routes use the same private owners. `result_custody.py` records an
output directory inode before sending native work; source crash recovery waits
for the inherited reader fence, reclaims only that exact result and known files,
and preserves foreign/changed content and its quota. Native subprocess creation
sets umask 0077 without changing Core or immutable package bytes.

`worker/runner/demucs/process.py` supervises `packaging/skulk-demucs/` under an
isolated interpreter, with complete file/digest checks, bounded progress,
process-group cancellation and parent-death cleanup. It is not yet registered in
bootstrap, placement, engine inventory or REST. Dependencies stay outside Core;
the exact local HTDemucs safetensors artifact is fully hashed before loading.
`worker/runner/demucs/resident.py` adds a private `--serve` model lifetime:
actual weight verification/FP32 placement precedes ready, and Core compares
installed payload, weight, device and thread policy. Serial correlated bounded
records reuse the loaded model. Absolute control/execution/verification deadlines,
separate terminal admission, idle liveness withdrawal and inherited lifetime
fencing apply. Cancellation/failure drains before deleting only incomplete output;
failed drain retains ownership for retry, while complete outputs survive reload.
This does not register a worker/backend or publish ready capacity. Candidate CI
exercises actual sealed reuse, inference cancellation/reload and owner death;
synthetic fixtures are not musical or full-workload qualification. Warm result
load time is zero and process RSS remains a lifetime high-water mark.
Native codec/probe checks run separately via `packaging/skulk-demucs/verify_runtime.py`
inside the candidate native environment. Packaging must dereference the canonical
contract symlink; a source-tree path is not a distributable runtime dependency.
The candidate producer (`build_wheel.py`) requires clean committed inputs and
seals a complete platform hash lock plus the `python.json`-pinned standalone
3.12.13 interpreter into deterministic wheels. `verify_package.py` performs fresh
offline installation and checks expanded import bytes against original wheels.
Build-tool typing uses `pyrightconfig.build.json` under Core's 3.13 interpreter;
native typing uses the separate `pyrightconfig.json`. The four-platform workflow
(`macos-arm64`, `linux-amd64`, `linux-arm64`, `windows-amd64`) executes installed
CPU candidates, not development import paths. On Windows (`win32`), native workers
use `venv --copies`, enroll the suspended launcher in an owned Win32 Job Object
before instruction zero so its `interpreter/python/python.exe` child is born inside
the job, and hold `<lock>.children` fences for directory custody. This does not
register the production cache/provisioner, ready backend or accelerator support.
`provisioning/demucs_package.py` is now the canonical dependency-light package
contract, expanded Python/venv/import validator and fresh bootstrap; standalone
`package_inputs.py` links it. Bootstrap accepts an explicit command runner;
verification exposes cancellation checkpoints and never trusts local completion
receipts as integrity evidence. Complete cache orchestration/readiness remains
unregistered. Keep standalone producer and cached-tree refusal tests in sync.
`provisioning/native_install_process.py` supplies the supervised bootstrap
command runner. Its standard-library guardian retains the owned session leader
and optional inherited build lock until descendant drain; controller loss kills
the complete group. Output is capped at 128 KiB per stream and 32 commands per
runner. Cancellation/deadlines must remain active while commands execute; never
reap the leader or delete installation files before the full drain. Native CI
runs actual process, lock and parent-loss cases on all three architectures.
Frozen Core must supply a verified guardian interpreter, not its application
launcher. `native_installer_data_files` and its PyInstaller hook/spec data keep
the exact guardian source available to that independent Python.
The owner may clean new installation files only when `runner.quiescent` is
true. A failed drain retains the original unreaped handle and blocks subsequent
commands; retry `runner.drain()` without reconstructing ownership from a PID.
The guardian catches TERM until final KILL so controller loss during drain
cannot release its watchdog/lock early; native commands retain default TERM.
`provisioning/__init__.py` lazily resolves legacy exports so native helper imports
do not initialize unrelated engines. Preserve their backing objects/signatures;
exercise cold imports in the small native controller environment as well as the
full Core environment.

The initiative cache controller `provisioning/demucs_runtime.py` verifies CPU
package/payload/ABI before execution, serializes disk and per-build preparation,
uses stable UUID installations and rechecks every cached byte before CPU/MPS
probing. Offline mode never downloads; complete unpublished generations can be
recovered after verification. Selection records are not integrity authorities.
Retain the controller for the worker lifetime and cancel/join a running prepare
before close; failed cleanup retains its original runner for retry. Never delete
old or possibly published generations. Cleanup retries drain first and reacquire
the global cache fence before touching files. Persistent `published/<uuid>`
markers protect generations once handed out, even after selection changes;
they never authorize integrity or execution. Downloads checkpoint each raw
transport read rather than waiting to buffer a large chunk. This is not worker/backend/model-ready
registration. Protected filesystem helpers are shared in `utils/runtime_files.py`
with compatibility reexports from the old extensions path, avoiding plugin
initialization during engine preparation. GPU profiles remain separate gates.

Native separator cards use `ModelTask.AudioSeparation` and frozen
`shared/models/separation.py::SeparationCardConfig`. Keep the registry's typed
`[separation]` contract in sync: one SHA-256 safetensors object, ordered native
stems, real transformer dimensions and a finite trained window. `/v1/models`
projects this model truth separately from speech/music and does not imply a
mounted runner. This metadata addition is not a replicated execution-task union.

A model card's `placement.compatible_backends` selects which engine serves it
(`bootstrap._resolve_text_engine`, backend tags in `src/skulk/shared/backends.py`):
- **`mlx`** (`worker/engines/mlx/`): in-process MLX on Apple Silicon; owns the
  generation loop, the multi-node ring, and MTP/speculative decoding. Native
  Qwen4 sidecars use `drafters/qwen4_sidecar.py`: the issued MLX-VLM head,
  native pre-mixer hyper-connection streams and target final mixer/projection,
  with strict floating-point head loading and request-private QSA cache rollback.
  Qwen4 cards keep `speculative_multi_node = false`; target recurrent and PLE
  state remain owned by the verification loop. Tool-call
  recovery wires per-dialect parsers onto the tokenizer by template truth
  (generic `<tool_call>`, Llama's unmarked form, gemma4, and Mistral
  `[TOOL_CALLS]`, which replaces mlx-lm's preinstalled family parser and falls
  back to it for the upstream call form; ids are digest-normalized to
  Mistral's nine-alphanumeric template requirement at render time). Muse
  Glimmer resolves by family default (always-on channel reasoning, ATEM
  tools, `reasoning_effort` mapped to the template's `reasoning_strength`)
  and owns one streaming channel/ATEM parser on this engine; the served
  engines parse it natively, vLLM through the card-pinned
  `vllm_reasoning_parser`/`vllm_tool_call_parser` pair, and the in-process
  llama.cpp binding predates the architecture. Single-node
  bundled vision models load through their native `mlx-vlm` family implementation
  so processor-specific image grids and multimodal positional encoding are
  preserved without routing supported native processors through PyTorch or
  `torchvision`; macOS still installs pinned `torchvision` for supported families
  that require Transformers' `AutoImageProcessor` fallback. Vision
  processor/preprocessing failures are terminal rather than falling back to
  text-only generation. Vision-capable instances use request-aware dual-mode
  scheduling: text-only cohorts use `BatchGenerator`, image-bearing requests
  use `SequentialGenerator`, and the two paths are mutually exclusive with
  FIFO mode boundaries. Terminal generation provenance is task-local.
  `mlx_quantized` runs in `BatchGenerator` (and `DualModeGenerator`) via
  `BatchableQuantizedKVCache` / `BatchQuantizedKVCache`
  (`worker/engines/mlx/batch_quantized_cache.py`) and can be configured via
  `inference.kv_cache_backend` + `inference.kv_cache_bits` (`2`|`3`|`4`|`6`|`8`)
  in `skulk.yaml` / `PUT /config` (or `SKULK_KV_CACHE_BITS`). Single-rank
  `SkulkBatchGenerator` batches and interleaves text prefill through
  `PromptProcessingBatch` (`insert_segments`) across plain `KVCache`,
  `BatchableQuantizedKVCache`, and hybrid `ArraysCache` + KV models (including
  text-only requests on VLM cards, non-zero temperature, and
  `repetition_penalty`, with full prompt history seeding and SSM checkpoint
  snapshots for `KVPrefixCache`).
  After load, each runner caps MLX's freed-buffer cache at a tenth of the
  recommended working set, at least 512 MiB (`SKULK_MLX_CACHE_LIMIT_MIB`
  overrides; 0 disables): left uncapped, generation filled it to about 9.5 GB
  beside a 7.7 GB model on a 24 GB Mac.
- **`mlx_audio`**: single-node speech backend vocabulary for upstream
  `mlx-audio` TTS/STT models. Skulk probes and advertises `mlx_audio` /
  `mlx_audio-metal` when `mlx_audio` imports on macOS. The speech runner is
  two halves: `worker/runner/speech/shell.py` (`SpeechRunnerShell`) owns the
  task loop, cancellation, tracing, error chunks, realtime frame sequencing
  and the audio/transcript chunk shapes for every speech engine, and
  `speech/runner.py` is the `mlx_audio` subclass that loads the model and
  calls it. A second speech engine subclasses the shell; it never copies the
  lifecycle. Mounted TTS models serve
  `/v1/audio/speech` through the speech runner; stable MP3/raw-PCM `stream=true` requires
  card-level streaming support. Mounted STT models serve batch transcription;
  cards with proven streaming support additionally expose typed SSE or
  progressive NDJSON from their actual model deltas. Production nodes also expose the built-in `tts@1.0.0` provider
  facade over that same core command/runner path, with raw MP3 media on
  `PROVIDER_DATA` and dynamic telemetry/admission tied to mounted capacity.
  Mounted STT models serve non-streaming `/v1/audio/transcriptions`. Ready
  mounted capacity also advertises the built-in `stt@1.0.0` batch transform:
  callers send bounded encoded audio as binary provider frames, half-close
  input, and receive one final transcript. Its core command path is shared
  with the REST endpoint. The
  stable `stt.realtime@1.0.0` bidirectional provider accepts mono PCM16
  frames on any API node with reachable mounted capacity, pins a
  `RealtimeAudioTranscription` task to one single-host instance, and feeds a
  true upstream streaming session through bounded ingress. Same-node input
  short-circuits locally; remote input uses node-addressed binary
  `REALTIME_AUDIO` packets over Zenoh and is not advertised when Zenoh is
  unavailable. PCM never enters State or the event log. It advertises only with
  reachable ready capacity and a card declaring both streaming and realtime
  support. `WS /v1/realtime` is a multi-turn OpenAI-compatible adapter over
  this provider: base64 24 kHz
  PCM16 at the API edge becomes raw Fabric media, and disconnect cancels the
  provider. `WS /v1/fabric/chains/speech` exposes the same hardened bridge as
  an explicit typed STT-to-chat-to-TTS composition surface; its session update
  selects optional mounted chat, TTS, and voice participants. Dashboard chat
  uses this path only when card truth and the local
  live provider tag agree, resampling AudioWorklet microphone frames to 24 kHz
  PCM16; batch cards keep MediaRecorder upload. Every production API also
  advertises `vad@1.0.0`, a stable bidirectional WebRTC VAD provider for
  8/16/32/48 kHz mono PCM16. It emits typed turn boundaries with bounded
  minimum speech, silence hangover, preroll, and maximum utterance duration;
  media is processed per call and never retained. Translation-capable STT cards
  serve `/v1/audio/translations` as a standard capability (card
  `audio.supports_translation` is the only gate; the whole `experiments`
  config section is now deprecated compatibility surface, accepted but
  ignored); TTS cards may expose model-native voices or checksummed bundled
  reference profiles plus preferred-language metadata through the Skulk
  `/v1/audio/voices` extension. Bundled profile IDs resolve to local audio and
  exact transcripts only inside the worker. Dashboard Auto selection pins the first language match across all
  sentence-sized requests in one response. The realtime transcription
  WebSocket accepts bounded server VAD and serializes utterances as distinct
  provider calls. Optional response configuration routes final transcripts
  through a mounted chat model and mounted `tts@1.0.0` provider; explicit
  cancellation and VAD barge-in cancel underlying model/TTS commands.
  Managed reference audio is accepted only as a
  bounded multipart upload for supporting TTS cards. Its bytes use the
  node-addressed `SPEECH_MEDIA` Zenoh data path, never State or the event log;
  the worker assembles them in bounded process-local memory and the runner
  removes its request-scoped temporary file after generation.
- **`audio_cpp_speech`** (`worker/runner/audio_cpp_speech/`,
  `provisioning/audio_cpp_speech.py`): served speech engine for nodes without
  `mlx_audio` (Linux and Windows AMD, NVIDIA and CPU). The worker starts an
  `audiocpp_server` built from the pinned audio.cpp speech revision (v0.9.7,
  families `qwen3_tts`, `fish_audio`, `parakeet_tdt`, `canary_asr`,
  `voxtral_realtime`) and drives its `/v1/audio/speech`,
  `/v1/audio/transcriptions` and `/v1/audio/transcriptions/live` routes. It is
  a DIFFERENT engine, package and pin from `audio_cpp`, the music engine: the
  music build stays on v0.8.2 and neither replaces the other. Lanes are
  `audio_cpp_speech-cpu`, `-vulkan` and `-cuda`; a speech card naming the bare
  engine accepts every lane, placement always picks a lane, and no card that
  is not a speech card may place there. `SKULK_AUDIO_CPP_SPEECH_BIN` names the
  primary executable (it serves every lane its own probe lists),
  `SKULK_AUDIO_CPP_SPEECH_VULKAN_BIN` and `_CUDA_BIN` name one lane each, and
  `SKULK_AUDIO_CPP_SPEECH_SPECS_DIR` overrides the model specs directory. A
  server is advertised only after it reports the pinned revision (the CLI
  prints an abbreviated commit, accepted as a prefix of the pin), enumerates
  the lane's device, and has the five pinned model specs beside it. Each
  lane's build identity is `audio.cpp-speech@sha256:<executable digest>`;
  placement stamps it on the shard and the runner refuses another build.
  `AUDIO_CPP_SPEECH_WHEELS` lists published wheels by variant and platform
  with each wheel's executable digest; a wheel is listed only after its exact
  bytes ran the models on its hardware. Listed: Linux CPU (x86_64, aarch64),
  Linux Vulkan (x86_64), Linux CUDA aarch64 (GB10, `nvidia:sm-12.1`), Linux
  CUDA x86_64, and Windows (`win_amd64`) CPU, Vulkan, and CUDA x86_64 (the
  x86_64 CUDA builds are compiled for compute capabilities 7.5, 8.0, 8.6, 8.9
  and 12.0; an NVIDIA GPU of another generation serves speech on the CPU lane
  or an operator's server).
  A wheel is offered only to a host whose platform tags include the wheel's
  (glibc 2.35 or newer on Linux, `win_amd64` on Windows; never musl), the check
  pip would make. The CUDA server finds NVIDIA's runtime libraries in the
  wheel's `lib` directory on Windows, in Skulk's Python environment, or,
  on a read-only install, in the user's copy of the CUDA llama.cpp engine
  (`user_cuda_runtime_library_dirs`). With a wheel listed, an eligible node (Linux or Windows, auto-provisioning
  on, full participation; Vulkan needs an AMD or Intel GPU; CUDA needs exactly
  one NVIDIA GPU of a generation the wheel was compiled for) offers the lane
  in `on_demand_backends`, and the worker's `InstallEngine` task installs it
  beside the model download. The runner subclasses the shared speech shell.
  One model is resident (`max_loaded_models: 1`): a synthesis model has one
  server entry, in streaming mode when the card streams, serving both
  streamed and complete responses; a transcription model has a whole-file
  entry and, when the card streams, a second streaming entry for
  `stream=true` and realtime, loaded on first use in place of the idle one.
  Streaming transcription input is followed by two seconds of silence
  (`STREAM_FLUSH_SILENCE_SECONDS`): measured, Voxtral Realtime otherwise loses
  its last one or two words. The server reads and writes WAV and PCM only, so
  `audio_cpp_speech/codec.py` converts uploads, bundled MP3 reference voices
  and MP3/FLAC/Ogg/Opus responses through `ffmpeg` (system, else the
  `imageio-ffmpeg` hard dependency across macOS, Linux and Windows). A reference voice is
  staged as a WAV and named by path. The server family comes from the GGUF
  header (`audiocpp.model_spec.family`, `audio_cpp_speech/gguf.py`), never
  from the card's `family`, which is Skulk's own vocabulary. Request options
  are sent only when the family's pinned spec declares them. Translation is refused. A request the
  server is still computing cannot be cancelled over HTTP, so cancelling a
  blocking request restarts the server. Memory admission counts weights at
  the llama.cpp overhead factor plus a 2 GiB working reserve
  (`estimate_speech_workspace`), against VRAM on GPU lanes.
- **`llama_cpp`** (`worker/runner/llama_cpp/`): in-process `llama-cpp-python` for
  GGUF on GPU/Linux nodes (Vulkan/ROCm/CUDA). Single-node. Dispatches through
  `ServedConcurrentDispatch` at width 1 (#692): generations stay strictly
  serial (the `Llama` object requires it) but admission is bounded, the
  supervisor task channel is bounded at 256, and every generation stamps
  serving node/backend and admission concurrency so the performance-envelope
  registry can observe this path. `enable_thinking` is honored on text models
  whose GGUF template reads it: `create_chat_completion` has no template-kwarg
  channel, so the runner wraps the default Jinja formatter
  (`TemplateKwargFormatter`) with a per-request slot the serial dispatch makes
  race-free; guessed family formats, vision handlers, and templates without
  the control are untouched, and an internals mismatch degrades loudly to the
  previous ignore-the-toggle behavior.
- **`llama_server`** (`worker/runner/llama_server/`): served-backend engine; the
  worker launches an external `llama-server` subprocess and proxies its OpenAI
  HTTP API (supervised in-process via `InProcessRunnerHandle` + `local_mp_channel`
  alongside `vllm`, `rpc_donor`, `audio_cpp`, and `comfy`
  unless `SKULK_INPROCESS_SERVED_RUNNERS=0`; opt-in wire-compatible KV
  quantization via `skulk.yaml` / `PUT /config` `inference.llama_server_kv_cache_type`
  & `inference.vllm_kv_cache_dtype` or env overrides
  `SKULK_LLAMA_SERVER_KV_CACHE_TYPE=f16|q8_0|q4_0` and
  `SKULK_VLLM_KV_CACHE_DTYPE=auto|fp8|fp8_e4m3|fp8_e5m2`; `facts/probe.py:probe_llama_cpp`
  isolates `llama_cpp` probing in a cached one-shot subprocess to avoid mapping
  GPU/LLVM drivers into the main daemon, and `utils/memory_tuning.py` caps Linux
  glibc arenas via `mallopt(M_ARENA_MAX, 2)` / `SKULK_MALLOC_ARENA_MAX`). The only path to llama.cpp's **native MTP** (`--spec-type draft-mtp`),
  whose orchestration lives in the server app, not `libllama` / the Python binding.
  Enabled per node via `SKULK_LLAMA_SERVER_BIN`; configured per model via the card
  `served_spec_type` / `served_spec_n_max` runtime fields. The node's
  `SKULK_LLAMA_SERVER_PARALLEL` slot count (default 16) is honored exactly, with
  `--kv-unified` above one slot so every slot keeps the full stamped window
  rather than `n_ctx / N` (#689). The stamped window is the fleet default
  `inference.served_context_tokens` (32768) unless the placement requests one
  (`context_tokens`, honored up to the memory fit or refused), because this
  engine reserves the whole window's memory at load. Exact prompt-plus-output reservations queue
  FIFO against that shared pool before generation, and an unavailable
  token-count probe reserves the whole pool as a fail-safe. A GGUF vision card
  becomes eligible when it pins one exact projector path and size at its
  immutable source revision; the runner verifies that projector against the
  installed manifest and passes `--mmproj` (`--no-mmproj-offload` on CPU).
  Vision plus served MTP is serial until concurrent multimodal serving is
  qualified. Multi-node RPC vision requires one homogeneous CUDA, ROCm, or
  Vulkan served tag, reserves the projector on the driver, and sends image
  media only to that driver. A request the server refuses (a prompt past
  the context window) is raised with the server's own message
  (`raise_for_server_status`), a context-size refusal prefixed with the
  API's context sentinel so it answers 400 rather than 500. A
  `TextEmbedding` GGUF card runs a dedicated `--embeddings` server instead
  (`llama_server/embeddings.py`): one slot, batch sizes equal to the card's
  required `context_length`, inputs truncated through the server's tokenizer,
  `/v1/embeddings` proxied into `EmbeddingChunk`. The engine
  coexists with `llama_cpp`; the managed-server-plus-proxy shape is shared
  with `vllm`.
- **`vllm`** (`worker/runner/vllm/`): second served-backend engine; the worker
  launches an external `vllm serve` process and proxies its OpenAI HTTP API. The
  GPU-serving fast path: continuous batching + paged attention hold latency flat
  and grow aggregate throughput under concurrent load where the single-stream
  engines collapse (Phase 0 spike, A100 gpt-oss-120B, 64-way concurrency:
  llama.cpp TTFT ~31s vs vLLM ~0.5s), while single-stream on non-FP4 GPUs the
  in-process engines can win. **Coexists** (not replaces): the planner picks by
  hardware + expected concurrency. Nodes advertise installed or on-demand
  `vllm-cuda`/`vllm-rocm` runtimes. The managed default is vLLM 0.32.0,
  complete hashed binary dependencies and managed Python 3.12.13; explicit
  `SKULK_VLLM_BIN` environments win. Recipe wheels and exact upstream mirrors
  use the append-only Foxlight index. CUDA uses cu129 rather than the default
  CUDA 13 wheel; ROCm uses the rocm723 release channel. The environment
  includes ninja, and the runner prepends its bin directory to PATH.
  DFlash/mtp and explicit parser pins remain card driven. The runner passes
  `--max-num-seqs` equal to its admission bound
  (`SKULK_VLLM_MAX_CONCURRENT_REQUESTS`, default 32): vLLM 0.31 refuses to
  start a hybrid model (Qwen3.5/3.6) whose sequence cap exceeds its Mamba
  cache blocks. Deep speculative depths (>= 8) also pin
  `--max-num-batched-tokens` against that cap so vLLM's
  version/hardware-band-dependent scheduler defaults cannot sink the
  draft-slot budget. Card `runtime.vllm_spec_method`/
  `vllm_spec_num_tokens`/`vllm_spec_draft_repo` map to
  `--speculative-config` (method `mtp` = native prediction heads,
  Qwen3.6-27B-FP8 measured 2.01x; method `dflash` = separate block-parallel
  speculator repo, the Laguna cards). Single-node
  text with tool calling: a card pinning `runtime.vllm_tool_call_parser`
  (explicit only, no family fallback; Qwen2.5 pins hermes) launches the
  server with vLLM's parser pair, tool requests run non-streamed to
  `ToolCallChunk` (llama_server shape), parserless cards reject tools
  loudly, and
  `TextGenerationTaskParams.tool_choice` now reaches every served engine.
  Logprobs / multi-node / vLLM-aware admission
  are follow-ups. Lifecycle (#653): teardown signals the server's whole
  process group (vLLM's EngineCore is a grandchild) with an orphan-sweep
  mop after graceful leader exit, and worker startup reaps init-reparented
  `VLLM::EngineCore` processes (argv[0]/comm marker match, per-pid
  re-verified before SIGKILL) before advertising capacity.
  `AcceleratorMetrics.compute_capability` (+ `native_fp4`/`native_fp8`, via NVML)
  is the capability signal for keying placement on GPU generation, not vendor.

- **`comfy`** (`worker/runner/comfy/`, `provisioning/comfy.py`): served
  audio-video engine over a pinned ComfyUI checkout (`COMFY_PIN`, release
  v0.35.0) in its own managed virtual environment with a hash-pinned torch
  wheel set (`COMFY_TORCH_WHEELS` on Linux: cu130 for aarch64 GB10 and x86_64 from
  the PyTorch index; for x86_64 Strix Halo, AMD's stable ROCm 10.0.0
  channel, `stable.repo.amd.com/rocm/whl-next`, twelve pinned artifacts:
  the `rocm` runtime packages with the gfx1151 device libraries, torch
  with its gfx1151 device packages, torchvision, torchaudio, triton; that
  channel publishes no digests, so they are recorded by downloading each
  artifact once; and `WINDOWS_COMFY_TORCH_WHEELS` on `win32` `x86_64`:
  cu130 `cp313-win_amd64` torch, torchvision, and torchaudio from the
  PyTorch index).
  Provisioned under `SKULK_ENGINES_DIR/comfy/<pin>/<variant>-<wheel-set
  digest>` (a wheel-set change reprovisions, never reuses) ON DEMAND, never
  at startup (startup only wires an install already on disk): video cards
  are listed by default (`SKULK_ENABLE_VIDEO_MODELS=false` hides them), an
  eligible node (Linux or Windows NVIDIA, or Linux AMD only on the gfx1151
  Strix Halo PCI id the ROCm wheels target; online; `uv` found via `PATH` or
  the bundled `uv` PyPI dependency, and `git` on `PATH` or, on Windows when
  `git.exe` is absent, the SHA-256-verified `COMFY_ARCHIVE_URL` tarball
  fallback stamping `.git/HEAD`) advertises the comfy tags in
  `NodeResources.on_demand_backends` as well as `backends`, and on Windows
  supervises install commands, media-input preparation, and the headless
  ComfyUI server via kill-on-close Win32 Job Objects, the placement
  preview's `engine_install` warns that the ~7 GB engine installs with the
  model, and the worker's `InstallEngine` task installs it beside the model
  download (one shared job per engine; `LoadModel` waits; the new interpreter
  must see the GPU or the install is removed; failure gives each waiter up
  with `engine_install_failed`). Placement prefers an installed engine among
  equals. `skulk doctor --fix` installs through the same path;
  `SKULK_COMFY_BIN` (the environment's python) plus `SKULK_COMFY_ROOT` (the
  checkout) point at a hand-built install instead. The runner spawns ComfyUI headless (loopback
  port, custom and API nodes disabled, Skulk-owned input/output/temp/user
  directories, an `extra_model_paths.yaml` exposing the staged artifact),
  dispatches graphs by the card's family: H3 retains its existing node graph,
  while `ltx-2.5` uses the LTX encoder, audio/video VAEs and joint latents,
  fixed 8+3 two-stage sampling and a pinned `latent_upscaler` companion.
  Exact-bundle card validation binds local upscalers, duration heads and
  alternative decoders to manifest paths/sizes and the primary revision;
  separately pinned external packs keep separate downloads and per-loader
  search roots: standard folder layouts strip
  their folder prefix, while flat/nested upstream paths remain relative to the
  exact staged repository root. Graph names and roots resolve together without
  copying or rewriting signed weights; primary bundle layouts stay strict.
  Source conditioning
  cannot advertise an aggregate input-file limit of zero. Valid card identities
  and compatibility remain independent of qualification coverage.
  LTX CUDA servers additionally use `--fast-disk` for disk-backed dynamic
  weight loading, limiting RAM offload residency beside GPU allocations on
  unified-memory systems. This family policy preserves GPU execution and
  ordinary admission and applies across compatible CUDA hardware.
  LTX ROCm servers use `--use-split-cross-attention`: the pinned default
  attention path lost prompt subject adherence in matched renders, while
  split attention recovered the requested subjects on the GPU. H3 keeps
  its existing attention policy; no tested-device allowlist is introduced.
  LTX image guides are reapplied at full resolution and cropped before
  upscaling/decoding. Multi-stage progress counts each sampler independently.
  LTX request contracts also carry explicit pipeline/decoder selection, guided
  negative conditioning and base-stage CFG/STG/modality scales, internal
  keyframe spacing, and bounded automatic duration. Dev two-stage graphs bind
  an exact distilled-refinement LoRA and freeze base audio during refinement.
  Companion mode limits are enforced in validation and file selection,
  and exposed as pipeline/decoder mode maps and duration-head mode lists.
  Alternative decoders and duration heads are separately pinned `video_decoder`
  and `duration_head` companions; primary component resolution excludes these
  auxiliary files. Generated keyframe tokens are stripped before upscaling.
  Duration prediction feeds the same bounded frame count into video and audio
  allocation; `video_probe.py` verifies actual dynamic container facts before
  publishing a manifest. Comfy HQ requires a placed instance stamped with an issued
  Res2s extension build; the ordinary Comfy core remains insufficient. Its base
  stage uses 15 intervals by default, a 0.25 distilled LoRA, per-modality guidance
  and rescaling, followed by three joint AV refinement intervals with LoRA 0.5.
  The output keeps base-stage audio. Standard HQ decoding removes internal
  keyframe slots before upscaling; DFR carries its detailing slots through
  refinement. DFR spatial and
  optional temporal refinement retain their exact companions and fixed Euler
  sampling. Model metadata exposes workflow-specific defaults and issued
  source/payload feature identities; consumers match the instance stamp rather
  than inferring an old instance's capabilities from newer node inventory. Native HQ job records report its published profile separately: no base-stage LoRA and the selected refinement strength, with video/audio rescaling 0.45/1.0.

  Cards retain broad compatible GPU backends; benchmark qualification is not
  a hardware allowlist. The H3 path binds onto its MiniMax H3 node graph
  (`graph.py`, the official workflow templates node for node; a request's
  `control`, `mask`, and `source` attachments, the `VIDEO_STRUCTURAL_ROLES`,
  never decide the mode, never count against the card's reference limits,
  and never reach the conditioning node, but load the card's `model_patch`
  ControlNet through `ModelPatchLoader` and apply
  `MiniMaxH3FunControlNetApply` after the sigma shift, so the scheduler and
  guider walk the patched model; `stats.engine` records what it read and
  the strength and window it applied), submits it
  with a caller-minted `prompt_id`, follows `progress_state` on the
  WebSocket, cancels through the jobs API, and hands the container plus a
  first-frame thumbnail to the worker like the test engine does. Renders
  dispatch through `ServedConcurrentDispatch` at width 1 with an admission
  queue held by the loop itself (the same loop the served text engines use,
  queue-less): strictly serial, but acknowledged on admission and queued in
  the loop rather than the pool, oldest first and never blocking the loop
  (the queue's depth is bounded upstream by the API's per-node job
  admission, not by the runner), so the worker's control loop is never held
  behind a render, later renders are still read, and a queued render is
  cancelled before it ever reaches the server (a cancelled running render
  is interrupted at its next sampling step). Before `LoadModel` the
  liveness poll is a no-op; after a fatal render error the server is torn
  down so the next task, the next queued render, or the idle poll ends the
  runner for the supervisor, and the renders still queued are failed by the
  runner itself rather than dispatched against nothing. Teardown
  signals the process group; worker startup sweeps init-parented servers
  launched with Skulk's `--user-directory`. Tags `comfy-cuda` and
  `comfy-rocm` (the ROCm lane launches with `ROCM_LAUNCH_FLAGS`
  `--bf16-vae` plus `--cache-ram N`, N = 40% of host RAM, keeping models
  resident without host-memory thrash, and `--disable-mmap` only for a
  weight file above 64 GiB); GPU-only, single-host. The
  runner treats ComfyUI's `execution_success` socket event as success but
  reads the outputs from `/history` only once the entry exists: ComfyUI
  sends the event from inside its executor and records history after the
  executor returns, a gap that on the ROCm lane spans seconds. The ROCm
  wheel set is AMD's stable ROCm 10.0.0 channel, whose gfx1151 BLAS
  libraries are complete for H3; the earlier rocm7.2 set from the PyTorch
  index lacked GEMM kernels the text encoder reaches on image-conditioned
  prompts and needed hipBLASLt routing plus a fresh server per render,
  both retired with that set.
  ADVANCING `COMFY_PIN` OR THE WHEEL SET IS A CHECKLIST
  (architecture-reference.md "Engine pin advancement").
- **`test_video`** (`worker/runner/test_video/`): deterministic test video
  engine for the audio-video substrate. Advertised as `test_video` /
  `test_video-cpu` only when `SKULK_TEST_VIDEO_ENGINE` is set; serves only the
  `foxlight/test-video` card (its TOML ships beside the engine, since it names
  no artifact and the registry can never supply it), for which
  the worker provisions a stand-in model directory at startup. Renders a seeded synthetic clip
  (MJPEG video plus 16-bit PCM audio in a hand-muxed MP4, JPEG thumbnail)
  through the real card rules, progress frames, terminal manifest,
  `OUTPUT_MEDIA` transfer, and job settlement, so `/v1/videos` works end to
  end on a node without a GPU. `SKULK_TEST_VIDEO_STEP_SECONDS` sets the
  simulated per-step wall time. Never enable it on a production node.

### Engine packages (add-on engines)

An engine Skulk does not name in its own code reaches a node as a signed
**engine package**: one engine build for one platform and one accelerator class
(the lane: metal, cuda, rocm, vulkan or cpu) plus an adapter program. Core holds
no engine name; never add one. The manifest contract, signature check and host
fit are in `provisioning/engine_packages.py`; engine publisher trust
(`v1/engine-trust.json`, a second signed target of the capability store, its own
client and retained copy, consulted at install only) in `engine_trust.py`; the
signed list of published builds in `engine_index.py` (it decides offers only and
never authorizes an install); install, activate, roll back and remove in
`engine_install.py`. A build's identity is the SHA-256 of its signed claims: the
generation directory's name under `SKULK_ENGINES_DIR/packages/`, the value in
`NodeResources.engine_builds`, and the build stamped on a shard. An optional new
manifest claim must leave the identity of every earlier manifest unchanged.

`src/skulk/engines/` holds the node side: `inventory.py` (what a node holds,
quick-checked, never hashed), `on_demand.py` (what it could install from its
kept index), `launch.py` (the adapter's environment is built from nothing; the
generation is never written), `protocol.py` and `adapter.py` (strict framed
control protocol versions 1 and 2; a channel failure ends the session and its
process group; calls are never replayed), `dialect.py` (engine-neutral chat
dialect v1/v2 feature negotiation, request building, and SSE/JSON parsing),
`estimate.py`, `actions.py`, `load_results.py`, `order_record.py`,
`options_record.py`, `compatibility.py`, `pin_record.py`, `updates.py` and
`cli.py` (`skulk engines`). One generic runner,
`worker/runner/engine_package/`, serves every package: lifecycle on the control
channel, tokens on the loopback port a load returns. Protocol 1 / Schema 1
builds load for one stream and keep the frozen v1 text/usage/reasoning dialect;
Protocol 2 / Schema 2 builds negotiate declared `chat` features (`text`,
`usage`, `reasoning`, `tools`, `images`, `logprobs`, `multi_stream`) and
`max_parallel_streams` from their signed descriptor, capped by
`SKULK_ENGINE_PACKAGE_MAX_PARALLEL_STREAMS` (default 16, upper bound 256). The
runner always uses the queueing dispatch loop (`queue_admitted=True`, at most
256 waiting) and reconfigures `ServedConcurrentDispatch` to the applied stream
count after load; never use the queue-less form at one slot, which stops
reading after the first waiting request and holds the worker's planning loop,
so a cancel for a waiting request arrives too late. Each active generation owns
asynchronous HTTP I/O and a cancellation observer: control cancellation does not
wait for another SSE line, and in multi-slot mode retiring a single-slot or
unsettled adapter fences concurrent streams cleanly. The observer drains its
control thread before releasing the permit. Without a response ID or a matching
acknowledged cancellation it retires the owned adapter; health then fails and
replaces the runner. No generation read timeout is added. Both a finish event
and `[DONE]` are required for SSE success; premature EOF is an error. Protocol 2
adapters may also return `application/json` completions, which undergo the same
no-tools scaffolding scrub as SSE streams. HTTP transport failures and
incomplete streams settle engine work before permit reuse; declared refusals
remain terminal outcomes. Settlement is shielded, attempted once, and its
control thread drains. Generation errors also mark the task failed, preserving
ordinary cancellation/runner-retirement precedence. Retirement withdraws
`base_url` before releasing the generation permit, so queued work cannot contact
a different listener that reuses the old port. Adapter close runs in `finally`
even if unload is interrupted by SIGTERM. The supervisor grants package backends
45 seconds for control/unload/group cleanup and 10 seconds after SIGTERM before
KILL, leaving built-in grace intact.

A package is eligible for a model when its verified Schema 2 `descriptor.json`
(bound strictly to the selected build digest on `NodeEnginePackage.descriptor`)
classifies the card's generic artifact facts (`engines/compatibility.py`,
`classify_model_compatibility`) as `compatible` or `unknown` (never requiring a
curated registry row, model-repo allowlist, or qualification record; missing,
stale, differently scoped, or failed qualifications never veto), OR when the
card names it in `placement.compatible_backends`, OR when the registry's signed
engine-support list names it (`registry_compatible_backends_for_node`). Scoped
technical `incompatible` descriptor verdicts exclude only that build/operation
with a clear reason and let other eligible engines proceed. When static
compatibility is `unknown` and a protocol-2 descriptor declares
`inspect.supported=True`, optional bounded metadata-only `inspect` may refine
it on local model files (`inspect_installed_engine_model` / `Runner._load_model`),
and any timeout degrades back to `unknown` rather than inventing `incompatible`.
A signed card without a curated architecture carries `unknown:<card id>`, so an
entry for it covers that card only. A placement with a `system_role` is never
put on a package (`without_engine_packages` in `place_instance`): keep that
guard so steward traffic stays on built-in backends. Placement stamps the
selected build's negotiated chat feature tuple onto
`BaseShardMetadata.engine_chat_features` so already-running instances retain
their feature contract even after a newer build is activated or rolled back,
and `Runner._load_model` refuses a control-protocol-1 downgrade whenever
Protocol 2 features were declared. A text card with a `vision` section stays
eligible: Protocol 2 builds declaring `images` receive `VISION_MEDIA` bytes and
OpenAI `image_url` parts, while builds without `images` serve text and refuse
image requests (`unsupported_request_reason` in `engines/dialect.py`). Both the
API's shared text dispatch point (`engine_package_refusal`, using the same
runner lifecycle filter as master) and master instance routing
(`text_generation_instances` via `instance_supports_text_request`) check
declared features so unsupported tool, image, or logprobs requests are refused
with a 400 before dispatch when no viable candidate declares them and otherwise
route only to capable instances; the runner keeps the same check as the final
guard. Only a card for another operation (music, image, video, speech,
embeddings, separation) is kept off packages in `_card_platform_backends`; never
add `card.vision` to that list, because most signed chat cards have a vision
section.

Which engine runs a model is decided by the first of three levels with an answer
for a node: a person's order for the model (`State.model_engine_orders`, set
only by `SetModelEngineOrder`, saved on each node), the card's
`placement.backend_preference`, then the built-in fallback with packages after
built-in engines. An order only ranks and never makes a launch impossible.
Optional per-model engine options live independently of signed model cards in
`State.model_engine_options` (keyed by `(model_id, backend_key)`, set/cleared
by `SetModelEngineOptions` -> `ModelEngineOptionsSet`, mirrored per node by
`ModelEngineOptionsRecorder` in `engines/options_record.py`, carried across
failover). Placement resolves `descriptor defaults -> per-model options ->
per-launch overrides` via `resolve_engine_options`, rejects invalid options
with `PlacementSettingsInvalidError` (`settings_invalid`), and stamps
`engine_options` + `engine_options_digest` onto placed shards.
Admission counts weights plus the build's declared overhead; the worker asks the
adapter what the exact load needs before dispatch and the master reserves the
larger figure (`EnginePackageNeedStated`, `State.engine_package_needs`). An
engine reports need only, never what is free.
A load states its settings outright (`worker/runner/engine_package/request.py`).
Drafting is on only when the installed build's signed manifest says so
(`EnginePackageClaims.drafting`, absent means off): whether drafting helps is a
property of an engine build, so never add a Skulk-wide or per-engine switch
for it.

A load an engine package refuses falls back to the next engine. The worker
sends `RefuseInstancePlacement` with `engine_refusal_code`; the master
(`_replace_engine_refused_instance`) places the model again at the same width
with the refusing build off offer (`without_engine_builds`), on the same nodes
first, and keeps every build that refused in the chain off offer
(`_engine_refusal_lineage`) so the chain ends. It is a call inside the existing
`RefuseInstancePlacement` case, not a branch: one more branch in that match
makes basedpyright give up on the whole function. Only `unsupported_model` is
remembered: the node reports it per exact
`(build, artifact_identity, operation, options_digest, node_conditions)` scope
(`NodeEnginePackage.unsupported_models`, in memory, cleared by a later load of
that exact scope or by a restart) and `place_instance` takes only matching
scoped builds off offer (`without_scoped_unsupporting_builds`,
`engine_builds_unsupporting`). Memory pressure, OOM, cancellation, timeouts
(including `inspect_timeout`), and transient feature/settings refusals are
never cached as permanent incompatibilities. A shard that names its engine
explicitly keeps it.

Changing a package is a command to the node that holds it (`ChangeEnginePackage`
-> `EnginePackageChangeRequested` -> `EnginePackageChangeCompleted`), reachable
from `/v1/engines`, `skulk engines` and the dashboard (Settings, Add-on engines);
discovery `refresh`, side-by-side `stage` (including local signed bundles and
withdrawn-from-index manifest fetches within validity unless revoked),
stage-and-activate `update`, and guarded lifecycle operations with bounded
progress and cancellation run through `EngineUpdateService` (`engines/updates.py`,
dispatched via `StartEnginePackageOperation` / `CancelEnginePackageOperation` ->
`EnginePackageOperationRequested` / `EnginePackageOperationCancelRequested` /
`EnginePackageOperationCompleted`), enforcing `expected_active_build` and pin
guards atomically inside the lane commit lock and reconciling interrupted
staging directories on worker startup (`reconcile_engine_installations`).
`NodeEnginePackage` independently reports active/staged builds alongside
recommended updates from the kept index (`update_available`, `available_build`)
and per-node/engine/lane pins (`State.engine_package_pins`, ordered via
`SetEnginePackagePin` -> `EnginePackagePinSet` / `EnginePackagePinRefused` with
`expected_revision` and `pinned_build = None` unpin tombstones persisted by
`EnginePackagePinRecorder` in `engines/pin_record.py` and reconciled by highest
revision on startup). Placement, on-demand offers, and
`Worker._local_shard_fit_error` resolve to the pinned build and its declared
`conservative_overhead_bytes`.
A model that is running keeps its build, and nothing a model runs on is removed.
`skulk doctor` reports an unusable package and `--fix` only switches new launches
to another intact build; it deletes nothing, and its check must stay hash-free
because the same checks run inside node diagnostics.

`engines.packages_enabled` and `engines.package_channel` in `skulk.yaml` are the
controls (a packaged Skulk has no launch environment);
`SKULK_ENGINE_PACKAGES_DISABLE=1` turns packages off on one node at launch. Never
write the `engines` section for an untouched default. A node with no package and
none offered must stay byte-for-byte unchanged, telemetry included
(`NodeResources.engine_packages` is left off the wire when empty); keep the
tests that hold that.

### Which GPU a Linux node reports

A node publishes one accelerator and admits GPU models against that device's
memory. `utils/info_gatherer/linux_accelerator.py` (`reported_amd_gpu_device`,
pure rule in `choose_reported_vendor`) is the one place Linux chooses it:
telemetry (`_monitor_gpu_linux`) and the worker's memory guards
(`_local_usable_vram`, `_local_unified_memory_gpu`, `_local_carve_first_gpu`)
all call it. One vendor present: that vendor. AMD and NVIDIA both present: the
NVIDIA card, unless the AMD device is a discrete card with more dedicated
memory, or NVML lists the card and cannot read its memory. The choice for a
device is made once per process (`_decided`), because telemetry resolves its
device at startup while the guards ask before every load: re-choosing on a
changed reading would check a shard against a different GPU than placement
sized it for. So a PC with a Ryzen's integrated graphics and a GeForce card reports
the card with no setting; before, it reported the integrated chip and could
place no GPU model. `SKULK_GPU_TELEMETRY_VENDOR` (`nvidia` or `amd`) remains
as a pin and must never be the only way a common machine works: the desktop
apps have no place to set it. Engine lanes are still offered per vendor seen,
and binding a model to one of several devices is not built.

### Intelligent fabric (steward)
Read-only workload assessment uses `GET /models/assessment` and Steward's
`assess_inference` tool. Shared contracts in `shared/models/inference_assessment.py`
and `master/inference_assessment.py` reuse production placement, cache estimates,
current reservations and isolated hypothetical external hosts. It needs no model
benchmark and performs no provisioning. Estimated feasibility, loaded instances
and successful requested-workload serving remain distinct. Observed llama-server
slots share an aggregate context pool; other engines use serial replicas with
explicit uncertainty. Memory/resource/GPU receipt clocks are separate from
heartbeats. Model selection renders the same assessment, while the discovery
Burst chip remains advisory. Requested context filters candidates before ranking.
The shared `shard_admission_context_tokens` calculation keeps worker guards and
system-RAM reservations within a smaller stamped MLX context window.

Optional resident operator assistant, config-gated (`intelligent_fabric` in
skulk.yaml, default off). Identity = `BaseInstance.system_role` flagged
placement (additive schema field); the master's `_maintain_steward_placement`
planning-tick invariant keeps exactly one steward placed from the
`steward_models` preference list (Qwen3.6-35B-A3B GGUF then MLX, then the
parser-pinned vLLM FP8 card = the 35B tier, then the Qwen3.5-4B MLX/GGUF
cards, then the Qwen3.5-0.8B
GGUF universal floor so CPU-only fleets place one; both walks skip cards
`steward_candidate_is_servable` rejects, i.e. anything but a tool-calling
text card), tears down duplicates,
and inherits failover from election since the invariant re-runs on every
tick. A higher-preference brain must be stable for five minutes, is prestaged,
and replaces the old brain only after 30 seconds idle, with a 30-minute retry
cooldown after fallback. Every steward generation runs with thinking OFF
(`STEWARD_THINKING_ENABLED`): bench-measured, thinking degraded the
finalists' trust behavior, and it is the harness's request shape rather
than a card claim. GGUF steward cards must stay text-only or the vision
platform gate bars them from `llama_server`. Repair builders re-stamp `system_role` (same pattern as #658
exclusions). `TextGeneration.target_instance_id` pins generation to one
instance (mirrors SpeechSynthesis).

Every Steward turn obtains a fresh, bounded `get_cluster_state` tool result before any
model generation, after client history and middleware context. The harness supplies the
tool exchange itself; model tool selection cannot skip it. An unavailable or invalid
baseline ends the turn with the normal chat error and no generated answer. This also
applies to follow-ups, greetings, and both streaming and non-streaming clients.
Additional investigation remains model-directed; the baseline guarantees evidence
availability, not perfect interpretation.

Steward omits resident-model/service details from routine cluster summaries; explicit
questions about the steward or internal services may include them. Its version tool
returns actual per-node Skulk versions and commits, not just comparison status.
Standalone version questions receive verified build listings with unknown/partial
coverage preserved; matching builds do not establish release currency. The read-only
`get_capability_nodes` tool projects current `/state.capabilityNodes` advertisements,
owner status and bundle versions separately from hardware and inference backends.
Standalone capability-inventory questions use these observations directly; no current
advertisements does not prove nothing is installed, and discovery grants no execution
authority. These Steward views leave capability lifecycle and authorization unchanged.

Steward also projects immutable inventory observations before compaction, with
API read time, explicit scope, and null counts for missing or malformed source
sections. Read time is not telemetry freshness. A bounded set of standalone
node-count and download-status questions (for example, “How many nodes do you
currently have?” and “Are there any downloads in flight?”) receives a deterministic
answer from those observations without model generation. Compound, per-model,
action and other diagnostic requests continue through the model investigation.
Counts describe topology transport peers and node-staging records, not physical
hosts, capability nodes, Pods or model-store fetches. Queued, transferring and
retained terminal downloads remain distinct; unavailable per-transfer timestamps
prevent a claim that bytes are moving now. Exact counts survive detail compaction,
which prioritizes active downloads over terminal history. Backend support is
inferred only from advertised backend tags, never hardware vendor. This protects
the supported inventory answers; it is not a general semantic validator for
model-generated diagnostic prose.

Harness = `src/skulk/api/steward.py`:
bounded observation tools (state/resources/telemetry/data-plane/versions/
envelopes/per-node diagnostics and doctor/catalog), with state normalized into exact heterogeneous
node facts, non-overlapping operator placement/ready/terminal lifecycle
buckets, a separate internal-service bucket, and explicitly historical
terminal failures), plus inert ten-minute proposal tools for place, stop,
restart, and cancel-download. Proposal tools are supplied only when the chat
request has operator mutation authority; read-only steward chat remains broadly
available. The model has no direct mutating tool.
`ProposeStewardAction` / `DecideStewardAction` are serialized by the master;
`StewardActionProposalChanged` replicates the bounded audit. The dashboard uses
`GET /v1/steward/proposals` and the separately authorized
`POST /v1/steward/proposals/{proposal_id}/decision`. Approval is single-use and
revalidates current catalog, placement, ordinary-instance, and live-download
truth before reusing existing typed action paths. Place approvals reserve
capacity before State echoes; cancellation carries the observed attempt to the
worker for final identity validation and is forwarded only after durable
approval and dispatch-arm echoes. System roles are never
eligible. Stop teardown and restart teardown wait for the replicated decision;
both capture the complete reviewed instance state and share one target
reservation, so stale replacements and conflicting stop/restart approvals are
refused. Restart revalidates captured model-card truth before teardown. Restart
is two-phase: `approved` durably arms teardown, then the planner
waits for replicated deletion plus released-capacity telemetry before placing
the captured intent, failing after five minutes. 32 pending and a 128-record
audit target bound state while actionable recovery records are retained.
`dispatched` means command acceptance, not completion; the
master publishes terminal expiry when deadlines pass, and each planning pass
marks a pending proposal `stale`, naming what changed, once its reviewed
target no longer fits (`master/steward_staleness.py`, the same checks approval
runs). A promoted master
inherits the bounded proposal map in the new-session seed, reconciles
dispatched proposals for five minutes from dispatch, and reissues a missing
exact command effect once.
`SKULK_FABRIC_CAPABILITIES_DISABLE=1` is
the global master-side kill switch; it also fails carried dispatch recovery
closed after promotion. There is no autonomous approval policy.
8 steps per turn, rides the
normal chat dispatch path. Client surface = reserved virtual
model `skulk/steward` on chat-completions (client tools 400; trace as
reasoning_content; streaming via the ordinary adapters over
`run_turn_chunks`; the advertised command id cancels the whole turn via
`POST /v1/cancel/{id}`, routed through `API._steward_turns` to
`StewardHarness.cancel_turn`); `GET /v1/steward` = presence plus a derived `state` and
additive `desired_model`/`transition`/`progress`
(`disabled|downloading|starting|ready|degraded`); flagged entry in
/v1/models (`system_role`). The reserved id refuses with 503 (status
payload + Retry-After) before streaming when no steward is ready, keeping
the in-stream ErrorChunk for the post-preflight race. Ordinary deletion of
the steward is refused while the mode is on; the dashboard hides
`systemRole` instances. Canary: the lowest API-advertising node probes the steward
every 300s when idle-Ready (minimal pinned generation, code-checked, and an
expired deadline fails it even after partial text); the
failure run lives in `StewardCanaryState` so one failure already reads as
`degraded`, and 3 consecutive failures tear it down and the invariant
re-places (degraded-but-alive coverage; busy-wedge stays with the worker
wedge detector). `NodeResources.api_available` is explicit fleet truth for the
election (`--no-api` advertises false; true is the mixed-version default), so
the worker hosting the steward need not expose an API.

### Message Flow
Components communicate via typed pub/sub topics (src/skulk/routing/topics.py):
- `GLOBAL_EVENTS`: Master broadcasts indexed events to all workers
- `LOCAL_EVENTS`: Workers send events to master for indexing
- `COMMANDS`: Workers/API send commands to master
- `STATE_SYNC_MESSAGES`: Followers request the current session snapshot before replaying the retained tail
- `DATA`: Generated token/image/embedding/transcription/audio output, off the event log and master hot path. `DataChunk` carries `{command_id, kind, chunk?, sequence, owner_node}` with an explicit `started -> chunk* -> completed|failed|cancelled` lifecycle. `RunnerSupervisor` emits start and exactly one terminal; `API._apply_data` orders/deduplicates frames and converts unresolved gaps into terminal transport errors plus producer cancellation. Terminal task failures that beat a stream's lazy queue registration are buffered per command and drained at every stream family's registration site (text/image/edits/embedding/speech/transcription), so fast local failures cannot hang a caller. Zenoh is the shipping default, including for zero-config installs: startup auto-binds only a private-LAN or CGNAT fabric IPv4 (loopback on offline or public-only hosts) and uses multicast scouting when no explicit connect list is supplied; public listeners require an explicit override, while routed/Tailscale fleets provide explicit endpoints and retain multicast-off behavior. The Zenoh session is scoped and authenticated by the libp2p pre-shared key (network v0.0.3, `rust/networking/src/data_plane_trust.rs`; the key never leaves `swarm.rs`): multicast scouting uses a key-derived port on `224.0.0.224` (never Zenoh's shared 7446; logged at startup), every link is mutual TLS 1.3 chained to a key-derived Ed25519 authority (`tls/` is the only link protocol; Python rewrites operator `tcp/` endpoints to `tls/`), and because Zenoh's TLS dialer also trusts the public Web PKI roots, a default-deny access-control policy admits only links whose certificate carries the key-derived `.invalid` member name. Default-namespace clusters are therefore encrypted but joinable by any Skulk (libp2p parity). The namespace is never logged or served; logs and `/v1/diagnostics/node` carry only `namespace_fingerprint`. Zenoh keys by `data/<owner_node>` and short-circuits same-node output. Remote egress uses bounded independent per-command workers with owner/process admission caps and a five-second publish deadline, so a slow or missing owner cannot stall another local or remote stream; saturation fails only the affected stream rather than silently returning incomplete output. Every node advertises its startup-resolved `gossipsub`/`zenoh` choice in `NodeResources.data_transport`; worker nodes use the resource gatherer, while `--no-worker` nodes publish no backends and effective management-only participation from the node lifecycle. `/state` exposes `nodeResources` and marks a split live fleet with error-level `data_transport_mismatch` health reasons. `NodeResources.zenoh_connected_peers` (sampled via `ZenohPeerSampler` behind a 90s startup grace) additionally raises error-level `zenoh_isolated` when a Zenoh node holds 0 authenticated member transports while other live nodes advertise Zenoh (the multicast-unreachable remote-member shape), plus a recurring local warning. Mixed transports remain unsupported and unbridged. `NodeDiagnostics.data_plane` and the dashboard expose lifecycle, first-byte/span, ordering, queue, drop, and publish metrics. Existing OpenAI audio edges retain base64/JSON; provider streaming uses `extensions/streams.py` JSON headers plus raw inline media or staged blob references. This is a wire change: deploy same-version fleets only.
- `PROVIDER_DATA`: Extension-provider media in its own type family, off the event log/master/State. `ProviderStreamPacket` routes each direction to its receiving node; wire framing is a bounded length-prefixed JSON lifecycle header plus optional raw media bytes (1 MiB inline cap) or a staged blob reference. It shares DATA's same-node short circuit and dedicated Zenoh loop, with bounded queues keyed by owner/call/direction, admission caps, publish deadline, rejection behavior, and egress diagnostics. `ExtensionContext.stream_capability` opens through a control-sized peer request and returns output frames plus a caller input sink for client-streaming/bidirectional modes. Both directions enforce `started -> chunk* -> terminal`; caller `complete()` half-closes input without ending provider output. `NodeDiagnostics.provider` exposes bounded per-capability admission, input-queue, media-volume, first-output, terminal, and cancellation metrics without retaining payloads or completed call IDs. Same-version fleet required.
- `PROVIDER_RPC`: Node-addressed unicast Zenoh capability control-plane (`provider_rpc/<target_node>`, `src/skulk/routing/provider_rpc.py`) carrying paginated `describe` (with `if_none_match` revision caching over a bounded per-node LRU and `offset`/`next_offset` pages capped below `MAX_PROVIDER_RPC_BYTES`), `call`, `stream_open`, and `stream_cancel` as 4-byte length-prefixed canonical JSON packets. Nodes advertise support via `PROVIDER_RPC_ZENOH = "host:provider_rpc_zenoh_v1"` in `NodeResources.hardware_classes` (rolling-upgrade safe); Python Skulk nodes advertise it when Zenoh and `API` are active, while callers do not require `api_available=True` so standalone/embedded `participation="capability"` nodes (`api_available=False`, excluded from inference placement and election-observer only via `Election(can_be_master=False)`) can serve capabilities and launchable `CapabilityNodeSurface` app UIs (`build_app_surface_url`) without binding an inbound Skulk HTTP port. Callers fall back to HTTP `/v1/capabilities/*` for peers lacking the token. Inbound `call`, `stream_open`, and `stream_cancel` check `caller_node == source_node` for envelope consistency inside the cluster-mTLS trust boundary, and `CapabilityCall` supports optional `ScopedCallerContext` (omitted on wire when `None`).
- `REALTIME_AUDIO`: Built-in realtime STT PCM ingress, off the event log/master/State. `RealtimeAudioPacket` carries a bounded JSON lifecycle header plus raw PCM bytes from the owning API node to the selected single-host speech worker. It shares the Zenoh scheduler's bounded independent command queues and same-node short circuit; transport rejection is source-routed so only the affected provider call fails. Remote capability is unavailable without Zenoh. Same-version fleet required.
- `SPEECH_MEDIA`: Bounded speech input, off the event log/master/State. TTS reference audio requires node-addressed Zenoh. Batch STT audio is retained at the owning API until authoritative `TaskCreated` placement, then sent as raw frames to each selected speech worker; workers gate runner dispatch on exact sequence, task owner, count, and SHA-256 verification. Batch STT retains a target-filtered gossipsub fallback on the trusted fabric. Same-version fleet required.
- `TRACE_DATA`: Best-effort diagnostic trace payloads, off the event log/master/State. Each runner supervisor sends one terminal packet per traced task rank to the owning API; that API assembles the expected rank set under fixed task-count and age bounds before writing the Chrome trace. Same-version fleet required.
- `VISION_MEDIA`: VLM and image-edit input, off the event log/master/State. The API waits for authoritative `TaskCreated` placement, then sends an `opened -> chunk* -> completed` binary-framed stream directly to every selected MLX rank, or only to the `LlamaRpcInstance` driver because RPC donors never execute inference. Workers apply stream/frame/byte/age bounds and expose input to planning only after exact sequence, metadata, task-owner, and SHA-256 verification plus successful acknowledgement admission; timed-out acknowledgement sends retry while the task remains gated. Each target returns `accepted`, and a bounded missing-ack deadline fails the source request. Vision ingress has separate bounded network-receive lanes and a separate remote dispatcher; `NodeDiagnostics.visionMediaEgress` reports router pressure and `visionMediaIngress` reports worker retention and outcomes, so uploads cannot delay control receive, consume generated-output capacity, or fail invisibly. Same-version fleet required.
- `OUTPUT_MEDIA`: Finished video containers (and optional thumbnails), off the event log/master/State. The producing worker streams `OutputMediaPacket` frames (`opened -> chunk* -> completed`, raw bytes, purpose `video` or `thumbnail`) to the owning API, which assembles them in its `VideoStore`, verifies size and SHA-256, and returns `accepted` or `transport_failed`; the worker keeps its local copy until acknowledged or a five-minute deadline passes. `VISION_MEDIA` doubles as the reference-attachment ingress for `VideoGeneration` (`payload="reference_media"`, raw slot-keyed bytes, larger bounds, per-slot digest verification before task-local files are written). A video job completes only when the terminal `VideoChunk` on DATA and the verified container have both arrived. Callers drive renders through the OpenAI-shaped `/v1/videos` job family (create as JSON or multipart, list, retrieve, `content`, cancel, delete); every job failure path funnels through `API._finish_video_job`, and the `VideoStore` evicts the oldest completed jobs to stay under `SKULK_VIDEO_STORE_MAX_BYTES`. Same-version fleet required.
- `ELECTION_MESSAGES`: Election protocol messages
- `AUTHORITY_MESSAGES`: Stable-installation-addressed, Ed25519-signed public authority consensus messages (prepare/promise/accept/vote/commit/catch-up). It has dedicated bounded Python egress, but currently uses the default libp2p gossipsub behavior; secret payloads never enter it.
- `CONNECTION_MESSAGES`: libp2p connection updates
- `TELEMETRY`: Workers, node-lifetime services, and API lifetime tasks offer `NodeTelemetry` without blocking into a bounded 256-key latest-value map, drained through a one-packet queue and dedicated gossipsub protocol/handler queues. The in-memory `TelemetryView` holds node resources/memory/system/identity/disk/rdma-ctl, extension capability tags, bounded capability-node summaries (`NodeCapabilityNodes`, projected as `/state.capabilityNodes` and drawn as topology satellites), the phone-pairing gateway role (`NodePairingGateway`, published only while a node holds the relay route and once on withdrawal), the payload-free `NodeHeartbeat`, non-terminal `DownloadPending`/`DownloadOngoing`, and bounded `NodeArtifactInventory` readings, and each node's `RestartRecoveryAdvert`; none enters the event log. Artifact inventory contains compact installed identity, model ID, size, completeness, last use, in-use state, store-host role, and truncation only. Its node-owned publisher exists even under `--no-api`, publishes at startup, after relevant storage/runtime transitions, and every 60 seconds; local receipt time drives freshness and node pruning removes it. Detached read-only records receive one full hash verification per stable file-stat fingerprint, preventing periodic repair scans from continuously rehashing model weights while invalidating cached trust after filesystem changes. The canonical catalog and manifests never ride telemetry. `GET /store/registry` synthesizes `store_local` entries for the advertised store host, projects other `node_cache` locations, and reports `syncing`/`current`/`degraded`/`unavailable` coverage. This lossy view is operator truth only; reconciliation retains direct verified `/store/storage` reads before transfer. Only download completed/failed outcomes remain in `State`, with opaque attempt IDs preventing delayed telemetry from overriding terminal/reset decisions; `effective_downloads()` restores the existing planner/worker/`GET /state` view. `GET /v1/diagnostics/telemetry` exposes aggregate local pressure. Heartbeat publishes every two seconds; ordinary telemetry and the last indexed control event remain liveness fallbacks, and `NodeTimedOut.evidence` persists the deciding ages. Connectivity readings (`node_network`, thunderbolt maps/cycles) deliberately remain ordered control state because they define the topology graph. Topology edges come from HTTP identity probes of advertised addresses PLUS authenticated libp2p sessions recorded as first-class edges (#662, refcounted per peer; the session edge is what keeps a NAT'd remote member out of floating-node limbo), with failing advertised addresses probed at a backed-off cadence. Same-version fleets remain required.


Text requests on existing placements also check their required return path in
`API._token_chunk_stream`: poll once per second only while waiting for output,
using the authoritative task's rank-zero producer, this API and fresh resource
receipts. Known Zenoh isolation yields `data_plane_unavailable`, cancels active
work (or finishes an already terminal task), and releases the API queue before
returning the error. Local delivery, unknown/stale resources and unrelated
isolation remain eligible; no first-token deadline is added. Buffered output
wins and polling does not reset the existing idle receive budget or count
consumer backpressure. See `api/tests/test_required_data_path.py`.

### Event Sourcing
The system uses event sourcing for state management:
- `State` (src/skulk/shared/types/state.py): Immutable state object
- Terminal placement teardown is explicit state truth: workers send
  `FailInstance` for runner/trust failures; the master records
  `InstanceFailureRecorded` before `InstanceDeleted`; and
  `State.instance_failures` retains the newest 64 operator-safe records.
  Ordinary `DeleteInstance` stops never create a false failure. The existing
  `/state` response and Skulk fabric cognition consume the same field.
- `PlaceInstance` deterministically uses its command ID as the resulting
  instance ID. `POST /place_instance` returns both fields so clients correlate
  concurrent same-model placements with exact runtime truth.
- `apply()` (src/skulk/shared/apply.py): Pure function that applies events to state
- Restart recovery (`src/skulk/recovery/`, initiative `initiative/restart-recovery`): every node keeps an on-disk record of placement intents (by stable `node_install_id`) and the steward proposal audit; a cold-started master seeds event 0 from it with all restored proposals terminal and `State.restart_recovery_pending` set until `RestartRecoveryCompleted`. Nodes never overwrite their record while that flag is set. After the 60 s settling window the master requests each recorded placement once (`_restart_recovery_events`, helpers in `recovery/restore.py`) through the steward placement path, threading one instance map, preferring the recorded machines by install ID and then the planner; a missing card or `PlacementError` records one `placement_failed` failure, nothing is stopped to make room, and missing node info retries for 300 s. Completion follows only after every placement was requested or reported. A cold start that has seen more than one node (latched) first chooses the freshest record across nodes from each node's `RestartRecoveryAdvert` TELEMETRY reading, fetching a peer's over `GET /v1/internal/restart-recovery/record` (advertised port and addresses, answering node verified; `_require_cluster_peer_read` also admits direct Origin-less link-local/IPv6-ULA peers so Thunderbolt-only clusters work), waiting up to 120 s for adverts (including from a peer seen during recovery that left while its record may be fresher, `awaited_peers`) and the recorded machines; already-running intents are skipped, except instances the same pass's dead-node cleanup will delete, so a promoted master never places twice or loses one. Every original machine exclusion is retained by install ID (`excluded_install_ids`) on restored commands and instances, even while connected, so a fresh recorder does not lose an exclusion when the machine rejoins under a new peer ID. A placement that vanishes while one of its machines is disconnected stays in the record for 10 min (`carry_departed_placements`) so a staggered shutdown keeps the departed machines' models; stops, repairs, and returning machines drop it at once. `State.restart_recovery_placements` (seeded from the master's record, updated by `RestartRecoveryStarted(placements, intents)` when the settled plan changes) drives the dashboard's "Bringing back N models" banner, and the same event carries the settled plan (`State.restart_recovery_intents`, carried by failover) so a master promoted mid-restore finishes it without the chosen record's node; the Settings toggle `restart_recovery.enabled` (default on, read at master creation) skips placement restore but still restores proposal history. `SKULK_NO_RESTART_RECOVERY=1` opts out entirely.
- A model returns with its own machine (`src/skulk/recovery/departures.py`, `Master._departed_placement_events`): restart recovery is cold-start only, and a single machine that restarts in a running cluster comes back under a new node ID after the master tore its placements down (`node_unavailable`). The master stamps `BaseInstance.host_install_ids` on every instance it places (`place_instance`; `_create_requested_instance` overwrites the caller's value for an exact instance), keeps each ordinary instance it tears down for node loss as a `DepartedPlacement` in `State.departed_placements` (`DepartedPlacementsChanged` carries the whole list, at most 32; failover carries it), and places the model again on the same machines once the teardown is applied and all of them are connected (a node being timed out does not count as back). Once only: dropped after `DEPARTURE_GRACE` away, when more copies of the model and width run than `other_copies`, or after one `placement_failed` record (a `PlacementError` is retried for `RETURN_SETTLE_SECONDS`, missing node information for 300 s). Never another machine, never a stop to make room, never the steward, never while `restart_recovery_pending`; `restart_recovery.enabled` and `SKULK_NO_RESTART_RECOVERY=1` turn it off. The pass reads the dying instances before anything in the planning tick awaits; keep it there. Telemetry identity is published once a minute, so never make the stamp optional for recognizing a machine: a master that started seconds before the old node died has not seen it.
- Master admits only the explicit durable control-event allowlist, indexes and
  broadcasts those events, and payload-free skips any decodable non-control
  event before ordering; workers apply indexed control events
- Operator identity and mutable authorization are a separate security plane;
  they must never be represented as `State` fields or ordinary Skulk events.

**Versioning: all nodes in a cluster MUST run the same Skulk version and source build before serving workloads.** Mixed-build clusters are a degraded deployment window, not an interoperability mode: correctness-bearing events, commands, state, telemetry envelopes, and DATA types remain strict (`extra="forbid"`), with no dual-publish, legacy-event bridge, or snapshot-hydration shim. Operational diagnostics are the only tolerant boundary: peer node/capture responses ignore unknown additive fields recursively, additive counters require compatibility defaults, `/v1/diagnostics/cluster` reports aggregate/per-node `versionStatus`, and `/state.nodeHealth` warns with `version_mismatch` until identity telemetry converges. This preserves rollout observability without claiming cross-version inference compatibility. See `website/docs/architecture.md` "Deployment & versioning" and #293.

### Key Type Hierarchy
- `src/skulk/shared/types/`: Pydantic models for all shared types
  - `events.py`: Event types (discriminated union)
  - `commands.py`: Command types
  - `tasks.py`: Task types for worker execution
  - `state.py`: Cluster state model. `BaseInstance.excluded_nodes` persists
    the caller's per-placement exclusions so repair re-placements keep
    honoring them (searching with intent-plus-failed-nodes but stamping
    only the original intent, #658); `BaseInstance.excluded_install_ids`
    retains stable machine exclusions even while connected; restart recovery
    carries every original stable ID, `place_instance` resolves it through
    `node_install_ids`, and every repair builder preserves it
- `src/skulk/shared/models/`: persisted model metadata and capability resolution
  - `model_cards.py`: declarative model cards plus remote-first signed-catalog loading (only TUF verification and the catalog's top-level shape can refuse a snapshot; every per-card fault, whether an unreadable envelope, missing provenance, envelope/body disagreement, invalid card, repeated alias or unknown vocabulary, skips that card with a once-per-process warning, a snapshot with no readable card keeps the last-known-good catalog, header facts come from `v2/gguf-metadata.json` before `v1/gguf-metadata.json` with unreadable entries dropped alone and no cap on the descriptive `metadata_bytes`, and a card whose `min_skulk_version` floor is above the running release is skipped the same way wherever it loads); `ModelCard.load` is catalog-only so API reads and launches cannot implicitly authorize an unknown Hub repository, while trusted local tools opt into `load_or_fetch_from_hf`; registry artifact aliases are distinct from `source_repository`; Skulk ships no cards (catalog = signed registry + installed `.skulk/installed-card.json` records + custom overrides; an empty catalog logs one warning naming the remedies); in-process catalog maps (`_card_cache`, `_registry_current_cards`, `_offline_catalog_cards`) are backed by `card_store.py:CompactModelCardMap` (unnamed OS-managed temp SQLite with 1 MiB page cache + zlib JSON + bounded `SKULK_MODEL_CARD_LRU_SIZE` LRU, default 128) with streaming staging ingestion so RAM stays O(1) at 10,000+ cards
  - `registry.py`: python-tuf client, embedded root trust, serialized 60-second refresh, and hash-bound last-known-good catalog
  - `remote_code_approval.py`: repository-code authorization and immutable execution checks; signed publication or explicit addition authorizes the exact pinned card regardless of evidence provenance, an installed card without a registry identity (recorded from a card an earlier release shipped) stays authorized, legacy executable custom cards without immutable revisions fail closed until re-added, and installed artifact identity remains independently verified
  - `capabilities.py`: normalized runtime capability profiles derived from model cards plus conservative family defaults
- `src/skulk/operator/`: stable operator identity, deterministic quorum
  certification, crash-fault consensus and recovery, bounded dormant proposal
  lifecycle, separate public consensus persistence, and encrypted authority
  persistence. Runtime libp2p `NodeId`
  remains unsuitable for mobile history, device membership, or authorization
  subjects; canonical node truth exposes the non-secret stable installation ID
  for those references and for restart targeting.

### Post-quantum feed signatures

`src/skulk/security/` verifies `foxlight-pq-companion-v1` ML-DSA-65 companions
(`<file>.mldsa`) beside signed feed files and each feed's `pq/policy.json`,
signed by its offline post-quantum root embedded in `security/pq_roots/`
(registry and store, ceremony fingerprints pinned by a test). `PqFeedGuard`
keeps a private per-feed state file: the policy version never goes down and
`required: true` latches forever. While optional, failures are logged and the
classical signature decides; once required they refuse like a classical
failure, and the last verified copy keeps serving. The model registry and
capability store (including engine trust) readers check on every refresh, for
Foxlight's feeds only (another URL has no embedded post-quantum root), through
`security/pq_tuf.py`. The store's catalog is checked under the retained store
policy's publisher role, and so are the engine index and manifests (through
the engine trust client, `security/pq_publisher.py`) and store-following
managed-plugin runtime releases. Old Skulk never fetches these files, so publishers can add
them without breaking released readers. The phone link's inner TLS listeners prefer X25519MLKEM768 with classical
fallback through `security/pq_tls.py` (an explicit group list where Python has
`SSLContext.set_groups`, OpenSSL 3.5+ defaults on Python 3.13, a one-time
warning otherwise). Never put ML-DSA keys inside a TUF root
while released readers would reject them; work lands on
`initiative/pq-hardening`.

### Rust Components
Rust code in `rust/` provides:
- `networking`: libp2p networking (gossipsub, peer discovery)
- `skulk_pyo3_bindings`: PyO3 bindings exposing Rust to Python. Its tokio
  threads outlive the interpreter, so code that runs on them must never call
  `Python::attach`: log through `log`/`tracing` (the bridge in
  `src/exit_safety.rs` drops records once Python is exiting), start futures
  with `exit_safety::future_into_py`, and return plain Rust data that becomes
  a Python object in `IntoPyObject`. `routing/tests/test_bindings_interpreter_exit.py`
  covers it.
- `system_custodian`: System-level operations

Windows (`win32`) serves GGUF text/vision/embedding models through managed
`llama-server` builds (`WINDOWS_LLAMA_SERVER_ARTIFACTS` in
`provisioning/manifest.py`), music models through pinned `audio.cpp` `win_amd64`
wheels (`cpu`, `vulkan`, and `cuda` in `provisioning/audio_cpp.py`), and native
image models through pinned `stable-diffusion.cpp` `win_amd64` wheels (`vulkan`
and `cuda` in `provisioning/stable_diffusion_cpp.py`), backed by DXGI + NVML GPU
observation in `utils/info_gatherer/windows_gpu.py` and kill-on-close Job Object
+ `SYNCHRONIZE` parent supervision in `worker/runner/_windows_job.py` /
`worker/runner/server_job.py`, defaulting to `full` participation while honoring
`--no-worker` and `SKULK_NODE_PARTICIPATION=management`. Ctrl-Break requests the same orderly
shutdown as SIGTERM, and outbound libp2p dials use a fresh local port
(`DIAL_FROM_FRESH_PORT` in `rust/networking/src/discovery.rs`) because Windows
refuses the listening-port rebind. No module may import a POSIX-only standard-library module
(`fcntl`, `grp`, `pwd`, `resource`, `termios`) at module level; import it in the
function that needs it or under a platform check
(`tests/test_platform_participation.py` enforces this). The bindings reach
Windows as a wheel built by `.github/workflows/bindings-wheel.yml` and published
to the Foxlight index by manual dispatch. `pyproject.toml` pins that wheel for
`win32` on CPython 3.13 and splits the source by platform, which is why the
bindings are a path source and not a uv workspace member (uv refuses an index
source for a member). The pin must equal the bindings version
(`tests/test_windows_bindings_wheel.py`), so a bindings version bump moves the
pin and needs the Windows wheel published from that branch before `uv lock`. Windows (`windows-x86_64`) pins the `win_amd64` `skulk-capability-kernel` (`0.7.2` cohort,
`native-node-windows-cohort.json` alongside retained `native-windows-cohort.json`
and `native-stable-cohort.json`) and admits `"win32"` in signed capability releases
and catalog entries. A Windows node keeps its own plugin service (see below): local
setup stages the service's copy and registers it there.
Local streams between the node, the plugin manager and plugin owners go through
`utils/local_transport.py` (endpoint directory, privacy check, `connect`,
`serve`, `discard`); it is the only module that opens or binds a local socket
or pipe or names an endpoint directory (`utils/tests/test_local_transport.py`
enforces this). POSIX uses a Unix socket. Windows uses a named pipe
(`utils/_local_transport_windows.py`) owned by and open to the account and
SYSTEM only; the client refuses a pipe served by another account, and a pipe
has no half-close. There is one transport per platform and no fallback. The
`Windows management node` CI job installs from the lock on Windows, imports
`skulk.main` and runs the Windows tests; add a test file to that job when it
has something only Windows can check. The job's runner is an administrator,
which the plugin installer refuses as it refuses root, so a test that installs
a plugin is skipped in the job's first test step. Such a test file goes in the
second, which runs through `scripts/run_as_ordinary_windows_user.py`: the same
account with its rights reduced to an ordinary user's (the token
`runas /trustlevel:0x20000` makes). That step fails if the rights were not
reduced. The runner has long paths switched on, so neither step checks the
path-length limit described below.
Owner-only runtime state (`utils/runtime_files.py`: `private_directory`,
`read_private`, `write_private`, `remove_private`, `RuntimeLock`) has a Windows
side in `utils/_runtime_files_windows.py`, built on the model-preservation
`safefs` seam: owner-only there means owned by the account with a protected
access list naming the account and SYSTEM only, so such state must be created
through these functions; a file or folder made by other means inside a private
folder is refused. `has_root_authority()` is the one test for "runs as root":
the effective root user on POSIX, the SYSTEM account or a process running as
administrator on Windows (`utils/_windows_account.py`). With these the plugin
manager, native capability kernel (`win_amd64`), and `--lifetime-stdin` owner
processes run on Windows (`windows-x86_64`). Plugin-hosting code in `extensions/` never asks who owns
a file or opens one link-safely by calling the operating system itself: it uses
`is_private_directory`, `open_private`, `sync_directory`, `examine`,
`open_unfollowed` and `create_file` from the same module, and a guard in
`utils/tests/test_runtime_files_platforms.py` names the two files that may
not: `service_bootstrap.py` and `service_registration.py`, which run on the
standard library alone (the second by path as root, on POSIX only; its
Windows half is `_service_registration_windows.py`, which uses the seam).
Add none. `no_other_account_can_change()` in the same
module is the rule for a file this account did not necessarily create, such
as one in the Python environment Skulk itself is installed in: on Windows its
owner, and every account its access list lets change it, must be the account,
SYSTEM or Administrators, and what others may read is not examined.
An installed runtime is laid out differently per platform, and only
`extensions/runtime_integrity.py` knows how: `runtime_interpreter()` gives the
environment's interpreter (`runtime/bin/python`, or `runtime\Scripts\python.exe`
on Windows) and `environment_command()` the `venv` call (`--symlinks`, or
`--copies` on Windows, where an ordinary account cannot create links and `venv`
would otherwise fall back to copies without saying so). Never spell either
path out. The Windows environment contains no link: its interpreter is a
launcher that finds the base through `home` in `pyvenv.cfg`. So the seal there
refuses every reparse point (a junction needs no privilege), requires that
each member is the account's and grants access to nobody but the account and
SYSTEM (`examine().exclusive`; inherited access counts, because `venv` and `pip`
create the files), checks that `home` is the base's folder, and records the
base (its path and the digests of `python.exe` and `python3XX.dll`, both
required: a base missing its library is refused, never recorded) in a `base`
field that a POSIX seal does not have. The base on Windows is
`sys._base_executable`: `sys.executable` is the environment's launcher there.
Adoption after an application move or update rewrites `pyvenv.cfg` and that
record; the launcher copies keep their sealed bytes.
The signed model catalog and the capability store read TUF metadata through
`foxlight_model_preservation.tuf_client.TufUpdater`, never python-tuf's own
`Updater`: that one keeps its trusted root behind a symbolic link, which an
ordinary Windows account may not create, so every refresh failed there
(`tests/test_platform_participation.py` enforces the import).
The runtime installer starts its child programs through
`utils/owned_process.py` (`start_owned`, `OwnedProcess.kill`/`close`,
`isolated_environment`): the whole tree can be stopped, and the child never
outlives the directory lock. POSIX does that with a new session and the
inherited lock descriptor, which covers the child and any descendant that kept
the descriptor (a program started with Python's `subprocess` closes it by
default); Windows with a Job Object set to end its processes when this
process's handle closes (`utils/_owned_process_windows.py`). The child is named
a member of the job in the `CreateProcessW` call itself, so it never exists
outside it; Python's process classes cannot do that, which is why that module
creates the process and supplies its output stream and exit wait. A Windows
file lock belongs to one process and is freed a moment before the job is ended,
so the child also holds `<lock>.children` open with no sharing and
`RuntimeLock` refuses a new holder while it is held. Releasing a child waits,
with no time limit, until every process of its tree has finished and let go of
its files. A terminal command that ends by running an installed program in
its own place (`setup-plugin`, `manage-plugin` in `extensions/local_setup.py`)
calls `hand_over(arguments, lock=)`, which does not return. POSIX replaces the
process with `os.execve` and the program inherits the lock's descriptor.
Windows can do neither, so there the program runs as an owned child with this
process's own standard streams and console, holding the children fence, while
this process keeps the lock, ignores Ctrl-C and Ctrl-Break (they reach every
program on the console and are the running program's to interpret), waits,
ends what the program left running and exits with its exit code.
`has_borrowed_identity()` in `utils/runtime_files.py` is the one test for a
set-user-ID process; it is always false on Windows.
The fixed environment an owned child starts with (`isolated_environment()`)
names the account's home and the interpreter's compiled architecture on Windows:
`USERPROFILE`, set to the profile folder Windows itself records for the account
(`profile_directory()` in `utils/_windows_account.py`), and
`PROCESSOR_ARCHITECTURE`, derived from `sysconfig.get_platform()` (`AMD64` or
`ARM64`), neither ever copied from this process's environment. A POSIX program
finds its home in the account database and its machine in `uname` whatever its
environment holds; on Windows an ordinary account's process finds its home only
through `USERPROFILE` and `platform.machine()` / PEP 508 `default_environment()`
only through `PROCESSOR_ARCHITECTURE`.
`utils/tests/test_owned_process.py` names the one module that still replaces
its own process itself, `service_bootstrap.py`, which does so on POSIX only.
The owner launcher (`extensions/runtime_service.py`) starts a plugin's owner
with `start_supervised` from the same seam: a long-running child that holds
one end of a lifetime pipe. Closing the launcher's end, which also happens
when the launcher dies, is the request to shut down; the child reads end of
input. The launcher's end is never inheritable. Unlike an installer child, a
supervised child is not ended by the system when its parent dies, on either
platform: it puts its own things away and holds the service fence until it has
gone, so no second launcher starts an owner beside it. One that does not go
within the bound has its whole tree ended (the process group on POSIX; a Job
Object on Windows, created without *kill on close* for this kind of child).
On POSIX that still works when the owner itself went just as the bound ran
out and only what it started is left: a group outlives its leader, and `kill`
signals it unless a live process now has the leader's identifier, which would
be a stranger. After a forced end the launcher waits up to five seconds on the
supervisor fence, because an ended process lets go of its files a moment
later and a group that reads as empty is not proof that it has (macOS stops
counting a process as a member before its files are closed).
Where the owner finds its end of the pipe is the one platform difference, and
`lifetime_arguments()` says so on the owner's command line:
`--lifetime-fd <number>` on POSIX, unchanged, and `--lifetime-stdin` on
Windows, where the pipe is the owner's standard input. The Windows argument is
explicit so that an owner started by hand never takes a closed standard input
for the end of a launcher. Qualified owner runtimes (`skulk-capability-nodes >= 0.18.2`,
current `0.18.3`) accept `--lifetime-stdin` and run over Windows named pipes
alongside the `win_amd64` native capability kernel (`0.7.2`); an older owner not
built for it exits at once and the lifetime reads `owner_exited`. Never send it on POSIX. The tests use a stand-in owner
(`OWNER_SOURCE` in `extensions/tests/test_runtime_service.py`, one source for
every platform). On Windows an owner takes the supervisor lock the way
`RuntimeLock` does there: an exclusive `LockFileEx` on one byte at offset
`0x7FFFFFFFFFFFFFFF`.
A service's own stop request goes through `stop_on_signal()` in
`utils/stop_signals.py`: `SIGTERM` and `SIGINT` through the event loop on
POSIX; Ctrl-C and Ctrl-Break on Windows, where the loop cannot register a
signal handler. `runtime_service` and `runtime_manager serve` both use it, so
the manager runs as a program on Windows.
The plugin service's own copy of Skulk (`extensions/service_snapshot.py`) and
the file that checks that copy before the manager starts
(`extensions/service_bootstrap.py`) run on Windows. The bootstrap may import
only the standard library, so it cannot use `utils/runtime_files.py`: it
restates that module's rules for both platforms, the two guards above name it
as the one exception, and `extensions/tests/test_service_snapshot.py` holds
it to them. `current_base()`, `base_identity()`, `manager_interpreter()`,
`manager_command()` and `manager_environment()` in the bootstrap are the one
place each of those is worked out; never spell them out elsewhere. On Windows
the copy's environment is built by a child that runs the base interpreter by
its real path (`venv --copies --without-pip`), so that `home` in `pyvenv.cfg`
names the base's own folder and not a link to it (uv reaches its Python
through a junction). The copy lies under `Lib\site-packages`, and the folders
the copy makes are created with no mode: Python gives `mkdir(mode=0o700)` an
access list on Windows that also admits Administrators. The seal
(`runtime_tree`) refuses every reparse point there, requires each member to
be the account's and to grant access to nobody but the account and SYSTEM,
and requires `home` to be the base's folder; the manifest also records the
base's library (`base_library_sha256`, the digest of `python3XX.dll`), which
a POSIX manifest does not have. A POSIX manifest is the bytes it has always
been. Windows cannot replace a running process, so there the bootstrap does
not become the manager: it joins a Job Object that ends its processes when
the bootstrap's handle closes, starts the manager as a child with the fixed
environment, ignores Ctrl-C and Ctrl-Break (the manager's to act on), waits,
and exits with the manager's exit code. However the bootstrap ends, the
manager and everything the manager started end with it. Staging refuses,
before it creates anything, a copy whose deepest file would not fit below the
service root on a machine without long paths (`copied_path_excess()` in
`extensions/runtime_integrity.py`): the copy's files begin 56 characters
after the root's path, so the 144-character file a development environment
holds needs a root of 59 characters or fewer. On Windows that root is fixed
inside the account's own folder, so the refusal names long paths as the way
out and never a shorter folder, which the owner cannot choose there.
Staging starts by measuring the host (`measure_host()`), and a Windows host
has a name: `current_platform()` answers `windows-x86_64` or
`windows-aarch64`, and `service_platform()` in the standalone registration
file mirrors it. On Windows the machine is taken from what the interpreter
was built for (`sysconfig.get_platform()`: `win-amd64`, `win-arm64`), never
from `platform.machine()`: that reads an environment variable there, and for
an ordinary account it answers nothing in a process started with a fixed
environment, which is how the plugin manager runs and how a service copy is
asked what it is. The first real copy on Windows named itself `windows-` and
every setup failed on it. The name describes the machine
and admits nothing: what a release may be installed on is decided by the
release. `_ReleaseFields.platforms`, the release and catalog schemas, and the
`0.7.2` native cohort admit `windows-x86_64` (`"win32"`), while POSIX-only
releases remain refused on Windows
(`test_no_published_release_installs_on_a_windows_host`) and `windows-x86_64`
releases install only on `windows-x86_64`
(`test_windows_release_installs_only_on_matching_windows_host`). Only x86_64 has
been run; `windows-aarch64` is a name and nothing is claimed for it.
On Windows the tests therefore use no stand-in host: a copy of the whole
installed environment is measured, sealed, asked for itself what it is,
verified by the bootstrap and serves as the manager.
Service setup (`extensions/service_setup.py`, and the node's own
`service_autosetup.py`) no longer asks the operating system who it runs as
or opens a registered definition itself. It reaches the registration through
two functions of `service_registration.py`: `owner_layout(scope)`, the layout
of the service that belongs to the account running this process, and
`registered_for(layout, base)`, whether the registered definition is exactly
the one that starts `base`; and it takes the base interpreter from
`service_bootstrap.current_base()`. Never read `layout.unit` or compare
`sys.executable` anywhere else. `connected_scope()` asks `owner_layout()`
before it reads the connection, so a host that cannot register reads
`unsupported` from the start and the Plugins page starts no setup there.
Setup counts the service as ready only when the manager that answers is the
one it waits for (`_serves()` in `service_setup.py`), never because some
manager answers. A manager records once, when it is constructed, which
service copy it runs from (`service_bootstrap.started_from(root)`: the
generation its interpreter's environment lies in, and the digest of that
generation's own manifest) and reports it in its inventory reply as
`runtime`. It never reads the selection (`core-runtime.json`) for this: after
a reload the old manager goes on answering for half a second with its
successor already selected, and must go on naming the copy it runs. A manager
that names another copy, or none (one started by hand, or from before this),
leaves setup waiting within its usual bound and is never taken for the
service. Asked again while such a manager still answers, setup waits again:
a sound registration is never made again to hurry a service along, because
that would restart it and, for a system service, ask for elevation. Do not
add a fallback that accepts a bare answer.
On Windows the service is a Task Scheduler task
(`extensions/_service_registration_windows.py`; the definition is
`WindowsServiceLayout` in `service_registration.py`). Windows has no service
manager for an ordinary account, so the account registers one task for itself
with `schtasks.exe`, with no elevation. The task's name ends in the account's
SID, because task names are one namespace for the whole machine and two
accounts need two. It runs as that account, in its
signed-in session, with ordinary rights, and only while the account is signed
in. Only that scope exists there (`registrable_scopes()`); a machine-wide
service is refused. The task is started every minute:
Task Scheduler restarts a task only after a failure, and the manager also ends
cleanly when it wants to be started again, so a restart on Windows takes up to
a minute where launchd and systemd take ten seconds. A start is allowed beside
a running one (`Parallel`): the startup file's own lock decides which is the
service, and a start that finds it held ends at once with success. Do not let
Task Scheduler refuse or queue that start instead. Refused (`IgnoreNew`, how
the task was first written), Task Scheduler shows the refusal, `0x800710E0`,
as the task's last result beside a healthy service for as long as it runs;
queued, it keeps one more start every minute without limit; and a second start
that ends with a failure shows that failure the same way. Setup still takes a
task written the first way for its own, and replaces it. It runs the base
`pythonw.exe`, which opens no console window; `current_base()` answers the
`python.exe` beside it. The service root is `Skulk\plugins` in the account's
local data folder, short because of the path limit.
Three rules follow from how `schtasks.exe` behaves, each seen on a real
machine. It answers in the system's language and reports every failure as exit
code 1, so nothing reads its words: whether the service still runs is asked of
`bootstrap.lock` (`service_bootstrap.LIFETIME_LOCK`), which the startup file
holds for as long as its process lives and setup creates. It prints a task in
the console's code page, which loses characters a path may hold, so the task
is read with the code page set to UTF-8 (the module's one use of `cmd.exe`),
and compared field by field (`task_fields()`), because Task Scheduler rewrites
what it is given. It cannot tell "no such task" from "could not read it", so a
task is replaced only after it was read and verified as local setup's own;
otherwise it is created without the replace switch, which Task Scheduler
refuses over an existing task.
Stopping has no signal on Windows. Setup switches the task off, creates
`service-stop` (`service_bootstrap.STOP_REQUEST`) in the service root, and
waits for the lock. The file stays until the service is installed again,
which removes it only once its own task is registered; while it is there a
start ends at once, so a stop holds even where the task could not be read and
so was not switched off. The startup file starts the manager in its own process
group, on a console without a window when it has none itself, and passes any
request to stop (that file, or Ctrl-C or Ctrl-Break at its own console) to the
manager's group as Ctrl-Break. Without a console it must first attach to the
manager's, and attaching resets a process's control handlers, so it registers
one again straight after; without that the request ended the startup file
itself. After 180 seconds setup ends the task, which ends only the startup
file; the job the startup file holds ends the manager with it.
A Windows node that was never set up therefore reads `absent`, and the
Plugins page starts local setup there as it does on macOS and Linux.
`extensions/tests/test_service_task.py` holds the tests. Because setup on
Windows now sets up a real service, `extensions/tests/conftest.py` closes two
things to every test there: asking where the account's data folder is, and
asking Task Scheduler anything. A test gives the service a folder of its own
(patch `local_data_directory` in `_service_registration_windows`), and one
that means to register a real task asks for the `real_task_scheduler`
fixture. Those tests run only where `SKULK_LIVE_TASK_SCHEDULER` is set, use a
task name of their own and delete it; the account must be signed in at the
machine.
Windows limits how long a path may be unless the machine has long paths
switched on (off by default): a directory's path may be 247 characters and a
file's 259. A generation folder on Windows is therefore named by the first 32
characters of the runtime digest, not all 64. `generation_directory()` in
`extensions/runtime_integrity.py` is the one place that builds a generation's
path; never spell `generations/<digest>` out. The digest stays the identity
everywhere: `staged.json`, the seal, selection and rollback check all 64
characters as before, and POSIX folder names are unchanged. Two digests could
share a short name, so on Windows the folder's first file, `runtime-digest`,
holds the whole digest, and `claim_generation()` and `check_generation()`
refuse a folder that belongs to another runtime, or holds something and does
not say whose it is, before anything in it is read, moved or written. Code
that reads an installed generation gets its folder from `owned_generation()`,
which makes that check; `generation_directory()` alone is for working out a
path without touching it. A test that builds a generation by hand claims it
first, as the installer does. The
owner runtime must derive the same name from the same digest; that is a
contract with it (Codex agreed to carry it into the Windows owner release).
With that name the deepest directory of an installed runtime lies 131
characters below its installation's root: `generations\<32 characters>\runtime\`, then 77
for a folder of the `pip` that `venv` puts in every runtime (pip 26.3; another
version may differ). An installation root longer than 116 characters therefore
cannot be installed into on a default Windows machine: `venv` exits with an
error. Compiled files (`.pyc`) lie deeper still, but Python skips one whose path
is too long, so a root from about 94 characters gets a runtime with some of
`pip`'s compiled files missing and nothing else different.
`runtime_path_excess()` in `extensions/runtime_integrity.py` measures all of
this from the bundled `pip` wheel and the runtime's own wheels (each member
where `pip` puts it, the metadata it generates under the temporary name it
writes it by, and the `Scripts\<name>.exe` it generates for an entry point), in UTF-16 code units as Windows counts them, and returns zero where no
limit applies. `RuntimeInstaller.check_path_room()` refuses with
`RuntimePathTooLongError` twice: when an install or a retry is requested,
before it is journaled or downloaded (`RuntimeDownloads.submit` and `recover`),
and in `stage()` with every file of every wheel counted, before the generation
folder exists. The first travels as the manager error `runtime_path_too_long`
with one integer, and the dashboard and the terminal installer print
`path_refusal_sentence()`. The second happens in the background, so it is
retained on the operation: `RuntimeOperation` and `InstallOperation` read
`recovery_required` with `error_code` `runtime_path_too_long` and
`path_excess`, the count, which no other record carries (both models refuse
one without the other, and a record written before the field existed still
reads). The terminal installer prints the same sentence for such an
operation and the dashboard words it in both places that explain a stopped
install; `recover()` clears the code and the count when it accepts a retry.
The plugin tests get a short temporary
directory on Windows for this reason (`extensions/tests/conftest.py`), and one
of them installs at the longest root that fits and one character past it, on
a machine without long paths only.

### Extension API (plugins)

`extensions/proposal_review.py` supplies provider-neutral proposal references and
safe review models through `NodeProposalReviewProvider`. Two `plugins:read` routes
in `api/plugins.py` list and review exact retained intent; managed owner IPC adapts
the same facet. Providers retain canonical input and approval/execution journals.
The read facet has no signing or execution method.

`extensions/proposal_actions.py` adds the distinct `NodeProposalActionsProvider`
facet: exact reviewed reference/revision approval, durable status, and explicit
interrupted-approval recovery. Both action routes require `plugins:approve` on
direct and relay paths; observations require `plugins:read`. Authenticated actors
come from the API, never request bodies. The Plugins dashboard renders safe terms
and retains only operation IDs across reconnect; it never replays submissions.
Provider policy, signatures, journals and cleanup remain outside core.


`extensions/managed_host.py` supplies fixed live policy/descriptor observations and
exact installed-target Fabric callbacks to isolated owners over protected local
IPC. `managed.py` adapts their steward discovery and inert invocation to the existing
steward provider facet. Host loss closes callbacks without replay; no approval key
is supplied. Inert proposal tools have a 20-second deadline, reads retain 5 seconds.

`api/operator_auth.authenticate_capability_owner` produces the process-local
`extensions/caller_identity.AuthenticatedOwner` only from actual direct request
authority; caller/issuer headers or payloads cannot choose it. This is one owner
realm, not human/account identity or an inference/delegation grant. Native calls
still need separate live policy and exact destination admission; no caller value
is replicated or advertised as execution capacity.

`extensions/managed.py` connects protected local owner registrations to separately
supervised runtimes without importing their SDKs. `DynamicCapabilityProvider`
supplies cached contracts for all four I/O modes for live loader lookup; static IDs retain priority
and conflicting dynamic claims are hidden. The loader reconciles dynamic telemetry
tags once per second. Owner health expires after three seconds; configuration
remains a separate facet when capacity is disabled or unavailable. Local setup
records live under `SKULK_CONFIG_HOME/managed-plugins/`; HTTP accepts no executable
paths. Shutdown stops observation, not independent owner/cleanup services.

`extensions/managed_streams.py` carries protocol-4 managed provider media through
protected per-call Unix connections, capped at 64 KiB headers and 1 MiB raw media.
The owner authenticates a separate child media channel so backpressure cannot
block primary health. One active call per child, eight-frame ingress queues,
300-second stream ceiling, input half-close, and cleanup acknowledgment before
terminal publication preserve Fabric lifecycle. Cancellation or bad output
invalidates/reaps that child through normal owner supervision; siblings and
unary calls retain their contracts. Old unary owners remain supported; streaming
requires protocol 4. No media enters State/event logs or imports a private SDK.

Native runtime envelope 3 carries release envelope 2 and exact canonical
protocol-five manifest bytes. `native_contracts.py` delegates their admission to
the qualified public compiled kernel; Core does not emulate its author/schema
rules. Native signatures and generation identities use the `skulk.runtime/3\0`
domain. The complete public source/profile identity and artifact-family wheel
hash/length are pinned. Staging retains `native-manifest.json` and checks the
fresh installed reader's full manifest identity and all four fingerprints before
completion. Legacy runtime envelope 2 retains its original signing bytes.
Runtime envelope 4 independently selects `control_profile: "skulk.calls/1"`,
public kernel 0.6.0rc1, and all six portable/managed/handshake/transport/composition/
calls fingerprints. Its signature and generation digest use `skulk.runtime/4\0`.
The installed reader also round-trips the compiled call codec. The bounded
migration window accepts envelopes 2, 3, 4 and 5; old envelopes retain their exact
0.4 binary closure and signing bytes. A compatible host reader cannot replace
an issued generation's pinned binary. Ordinary selection refuses changes between
legacy, native transport and native calls interpretations, even when state/schema
labels match. Such changes require explicit qualified state migration. Call-format
startup alone does not advertise native invocation or delegation capacity.
The PyInstaller native hook includes all six cohort receipts and the selected
reader metadata/licenses, refusing a missing receipt during the build.

Runtime envelope 5 and release envelope 3 independently select the published
0.7.0rc3, 0.7.0rc4, 0.7.0rc5 or 0.7.0rc7 inference cohort: portable2/managed2/handshake2/transport2/composition3/
calls2. Their signature/digest domains are `skulk.runtime/5\0` and
`skulk.release/3\0`. Staging validates the installed binary's thirteen baseline profiles plus
`skulk.discovery/1` for native7, exact manifest identity and calls2 framing. Native inference
registration retains full descriptor identities; it does not imply readiness.
Old issued runtime closures and signing bytes remain unchanged. Selection also
fences transitions into this interpretation, regardless of equal state labels.
The frozen reader carries all six cohort receipts, retaining all four issued inference closures.

`inference_callers.py` owns original client authentication and credential custody;
`inference_enrollment.py` verifies exact signed, persisted destinations without
requiring readiness. Settings → Inference access manages explicit dashboard/client enrollment independently of the general Settings draft; `GET /v1/inference-access/owner` supplies the authenticated manager-profile identity without granting permission. New client bearers are disclosed once in component memory only. `/v1/inference-access` supplies direct-owner revision-fenced
client/policy management. Credentials alone grant no effects, and provider login
never grants host permission. `native_inference_calls.py` and
`native_inference_hosts.py` serve `/v1/native-inference`: exact unary read/inference
calls and delegated calls over the existing role-authenticated owner channel.
The matching SDK 1 owner/Core candidate also forwards delegated streams. Reverse
`describe_inference` resolves one exact destination under an active parent;
`delegate_inference_stream` binds its original scope ID to raw media packets.
Core independently attenuates current caller and signed destination ceilings,
guards every media response, and retains parent custody through target cleanup.
These private operations require the matching owner candidate; they do not
change the published native profile bytes or grant ambient discovery authority.
`api/native_inference_service.py` shares a single broker across API adapters,
serializes protected host-generation replacement and drains before shutdown.
The owning API task retires an injected broker after all local/relay listeners
stop; an individual listener lifespan cannot close the shared broker. Standalone
routers retain ownership of their own service.
Trusted adapters can pin an observed full listing; fresh discovery must match
the runtime, child incarnation, native declaration and resource policy before
current caller admission. A selection is never a permission grant.
The explicit rc4 cohort also uses `native_inference_streams.py` for all three
stream modes. Its bearer WebSocket adapter carries exact protocol-six binary
packets; terminal delivery requires native end, control completion and call-tree
cleanup. `api/server_config.py` shares the production 2 MiB WebSocket
transport bound with installed qualification. Portable/2 JSON control values
remain bounded to 64 KiB; larger content uses per-frame-bounded input media. Per-call byte leases, independent directions and current write guards
keep cancellation scoped to its root. Signed connect/partial-I/O/write/cleanup
resource bounds do not become generation deadlines. Owner root retirement
requires actual cleanup acknowledgment or capture/reap of an uncertain process.
The owner independently checks current original-caller/effect/domain/runtime/mode
permission under the shared policy lock at the physical write; bounded authority
observation cancels active withdrawn work. Permission snapshots do not depend on
unrelated readiness. Native nullable caller, request and owner ceilings intersect
without a hidden generation deadline. Cancellation/uncertainty never permits
host replay. Governed effects and remote Fabric execution are not admitted by this adapter. Core holds no provider account/session or router
policy, and restoring capability state cannot restore Core client credentials.

Generic signed runtime verification and staging use `extensions/runtime_artifacts.py`,
`runtime_files.py` and `runtime_install.py`. Provider manifest policy stays opaque;
no plugin SDK import or host dependency installation is allowed. Offline stages
retain operation IDs, trust floors and interrupted generations under service-owned
storage. Cancellation must finish owned work and record successful completion;
it must never release the installer fence while a subprocess is still running.
`runtime_integrity.py` seals complete installed files and interpreter identity.
Verify the seal before starting private Python; use `-B` to prevent runtime
bytecode writes. A changed or missing seal requires explicit recovery.
`runtime_selection.py` owns journaled stopped-owner activation, explicit rollback
and retained-state disable. Selection must hold installer and supervisor locks,
preserve the highest selected sequence and never migrate configuration implicitly.
An explicit disable can withdraw stalled activation/selection without trusting its
release. Preserve both journals and the withdrawal link across restart; unpublished
old transitions become superseded and published ones remain complete. Never
supersede live work or a pending withdrawal, and never replay provider requests.
The atomic selection is desired state; service launch must revalidate current
core compatibility and runtime integrity before executing private code.
`runtime_service.py` provides that separate nonroot launcher. Keep its entrypoints
fixed (the archive's `__owner__` shim, or the `owner` launcher a signed wheel
declares under `skulk.capability_runtime`; never a caller-supplied module), inherit a lifetime pipe and service fence, discard private owner output,
and revalidate current trust and installed integrity while running. Those running
checks ignore trust and release expiry dates; dates gate review, download, staging
and activating a generation other than the current selection, and revocation is
what stops an installed release. Process health
is distinct from capability readiness. Never report fully stopped while a surviving
child still holds the supervisor fence, or couple independent cleanup to this service.
`runtime_controller.py` owns durable local lifecycle intent; preview before stopping
and retain exact operations across client disconnect and manager restart.
`select` retains a verified runtime with its owner stopped for local setup/migration
before identity initialization. Require later explicit activation and revalidate
trust during interrupted selection; never confuse it with invalid-trust disable.
`runtime_manager.py` provides the fixed bounded local management socket, with
host identity provisioned locally and no remote path/command selection. Unavailable
plugin runtimes must not remove manager inventory or operation-status access.
`service_snapshot.py` prepares an exact local service copy without mutating Skulk's
environment. Ship declarative resources in `src/skulk/resources` for wheels and
source distributions; retain the root `resources` symlink for source tooling.
Installed discovery must use the imported package without a checkout dependency.
Changed-source local setup may supersede a failed operation, retaining its journal
and profile and staging before service stop. Linux `WorkingDirectory` is a literal
path, unlike the quoted `ExecStart` argument list; accept only the exact old fixed
quoted unit for repair, never arbitrary owner-supplied unit changes.
Include declarative resources, remove editable path indirection, and
refuse unhandled startup hooks or links. The standard-library-only copied
`service_bootstrap.py` must run with site initialization disabled and verify the
complete runtime before exec; it accepts no executable override. Service-runtime
activation requires the manager stopped. Skulk transport IDs currently change at
startup; durable plugin identities must not depend on a permanently saved transport ID.
`managed_attachment.py` shares an API-lifetime local profile fence. Its internal
request must carry the actual live core measurement, not the manager's measurement
substituted for the API. `runtime_attachment.py` renews only journaled transport
metadata with affected owners stopped and their controller/service/child locks held.
Recover pending writes before owner startup; refuse foreign profiles/bindings and
preserve logical identities, selected generations, settings, receipts and budgets.
Keep attachment off remote HTTP management; it is local setup/lifecycle wiring.
The request also carries the node's Tailscale address as `serve_host` once the
bridge has seen it: a background `tailscale status` read at most once a minute, so
an attachment never waits on it, and sticky for the API lifetime, so a failed read
never withdraws it. Absent means "keep": the manager changes nothing until a new
address arrives. Then it stops the owners, writes owner-only `serve.json` into each
installation, records the same value in its own root `serve.json` last (the next
attachment finishes an interrupted write), and restarts them. `_load` brings each
installation's `serve.json` to the recorded address before its owner starts, which
covers new registrations and interrupted writes. Never move the address into
`owner.json` or `host.json`: owners parse `owner.json` strictly, and an older owner
or manager must keep starting. Protocol 3 owners hand it to children as
`Startup.serve_host`.


`extensions/managed_services.py` observes the protected connection generated by
local service setup. It discovers newly registered installations without an API
restart, shares the API attachment fence, and merges their ordinary configuration
and cached capability facets with existing extensions. Static extension names
retain priority. Missing or stale manager observations withdraw capability
admission even if a child later reports healthy. An explicitly disabled owner
withdraws its cached capability reservations so a replacement can become visible
without an API restart; unknown manager or selection state retains conflict
protection. Cached
nodes remain available for management. API shutdown releases observers;
the OS retains ownership of runtime and independent cleanup supervision.
`api/managed_plugins.py` exposes explicit plugin-scoped inventory, registration,
selection and durable lifecycle operations under `/v1/plugins/managed`. The
Plugins page restores server-retained operation references after reconnect and
never automatically repeats a mutation whose response was lost.


`extensions/runtime_download.py` owns durable signed-release download/staging for
one owner-configured HTTPS source per installation. Source/trust updates require
direct owner authority; remote plugin grants cannot replace publisher keys or
credential destinations. Feed credentials are write-only protected references.
Metadata verification precedes artifact transfer; exact signed sizes/hashes,
redirect refusal and bounded transfers precede offline installation. Manager-owned
install operations survive browser disconnects and retain interrupted work without
automatic replay. `/v1/plugins/managed` adds source readiness/configuration,
release inspection and install/status routes. The dashboard separates release
review, staging and explicit permission acceptance/activation; `skulk-plugin-service
manage` uses the same operations through the generated local connection.

The dashboard generates installation identities and provides an owner source form
with explicit publisher-key confirmation. Credential-only rotation retains source
and trust, and trust renewal preserves earlier revocations. Credential values
bypass Redux and browser persistence. Explicit installation recovery keeps the
original digest and operation ID while retaining separate attempt evidence;
selected, pending and sealed generations cannot be repaired in place.


The optional `NodeCredentialProvider` facet (`extensions/credentials.py`) exposes
separate write-only replacement/retirement and reference readiness for each
installed node. The generic API and managed-owner adapter carry bounded values
only on authenticated requests and protected IPC. Providers own durable operation
IDs, credential revision/declaration fences and cleanup history. The dashboard
keeps values out of Redux/browser persistence and reads metadata after uncertain
writes. Ordinary settings and replicated State never carry credential values.

Optional `NodeConfigurationProvider` (`extensions/configuration.py`) exposes stable installed-node settings independently of capability readiness. The `/v1/plugins` API and Plugins dashboard share plugin-owned schema validation and revision-fenced settings with terminal management. No credentials or configuration enter replicated State. Explicit plugin read/manage/approve grants are owner-controlled through `/v1/auth/plugin-grants`; existing pairings receive none, and broad operator write permission does not imply them.
Separately installed packages register a zero-arg factory in the
`skulk.extensions` entry-point group; `load_extensions()` discovers them once
at node startup (API-spawning nodes) with PEP 440 version gating against the
running Skulk (mismatch = refused loudly; same anti-pattern as mixed-version
clusters). Contract in `src/skulk/extensions/types.py`: chat middleware gets
`transform_chat_request` (pre-dispatch, on the API node) and
`observe_chat_response` (immutable summary, background task), plus an
`ExtensionContext` with `embed_texts` (in-process `/v1/embeddings`,
`API.embed_texts`). `publish_capability_node` / `withdraw_capability_node`
publish a bounded, credential-free summary of a managed capability node
(status, link surfaces, actions) that the dashboard draws as a satellite of
its host; `SKULK_TEST_CAPABILITY_NODE=<url>` publishes a stand-in one. Both hooks also run on the steward's bespoke turn
(`API._steward_extension_transform`): the turn is presented as the steward's
system prompt in `instructions` plus the operator history in `input`, and only
those two are read back. Invariants: every extension call is guarded (a raising
extension never degrades inference), extensions never own the chunk stream,
and no extension installed = Skulk unchanged. Kill switch:
`SKULK_EXTENSIONS_DISABLE=1`. Managed plugins are installed by the plugin
manager from signed releases; the host can also read one signed capability
catalog for discovery (`extensions/runtime_catalog.py`, host-scoped source and
discovery trust, `read_catalog`), which selects and installs nothing, and bind
an installation to a listing with consent (`install_from_catalog`, the
owner-only `POST /v1/plugins/managed/catalog/install`,
`install-plugin --from-catalog`): the listed feed becomes the source under the
discovery trust and the served record must be the one listed; staging and
activation stay separate consents. The default source is the built-in
capability store (`extensions/capability_store.py`): a TUF root shipped as
package data (`capability_store_root.json`: root version 1, two YubiKey root
keys at threshold one, a targets key separate from the snapshot/timestamp key;
a build without it has no built-in store) anchors one signed target, the store's
publisher trust, which `HostCatalog` seeds on a host with no source and renews
on every read while on the store (newer revision only, applied as published
with no revocation merge, hash-bound last verified copy offline). Revocations
stay with the catalog address that set them (kept per address in the state's
`revocations` map when the host leaves it, carried into any later trust for
that address, never into the store's or another address's). Discovery trust
floors are kept per catalog address (inside the state's `floors` map under a
`trust\n` key prefix, bounded separately from catalog floors), so a switch to
the store never lowers a private catalog's floor and a private trust is
compared only with that address's own history; the dashboard has the host
assign the next revision (`assign_trust_revision`). Installations bound from
the store (`follows_store` and the store revision taken, `store_trust`, in
their `release-source.json`; source and trust change as one journaled step,
`trust-transition.json`, completed on the next read; a legacy
`store-binding.json` marker is migrated into it on read) follow its trust
while running, never taking an older store revision than the one recorded: the node's hourly
`refresh_store_trust` (and store catalog reads) rewrite their
`publisher-trust.json` at the next installation trust revision via
`RuntimeDownloads.follow_trust` under one shared deadline, without touching
the source revision, and keep the built-in catalog's trust in step; no
verified trust for followers is a refusal, and busy followers (flagged in the
manager inventory as `store_trust_retry`, whoever's read deferred them) are
retried within five minutes. Private-catalog installations are unchanged. A private catalog replaces it;
`use_builtin_catalog` / `POST /v1/plugins/managed/catalog/source/builtin`
switches back. The node drives store-trust renewal per request because the
manager runs with a fixed environment; an unreachable store keeps its last
verified trust.

Optional `StewardToolProvider` offers bounded `extension_*` read and inert-proposal
tools through `extensions/steward.py`. The steward binds each model step to the
exact adapter and tool revision, filters proposals by caller mutation permission,
and rechecks eligibility before dispatch. No signing credential or effect approval
is passed; provider authorization remains mandatory. Hooks have cooperative
deadlines and sanitized failures and remain trusted installed Python code.

### Dashboard
React + TypeScript + styled-components frontend in `dashboard-react/`. Build output goes to `dashboard-react/dist/` and is served by the API when present. The installer and supervised launchd/systemd startup wrapper build these assets with Skulk's pinned bundled Node.js runtime, retaining compatible system Node/npm only as a recovery fallback. Only an explicitly headless node (or one with no `SKULK_DASHBOARD_DIR`) sets `DASHBOARD_DIR=None`, skips the mount, and serves the API without the UI.

Styling is theme-token-driven (`dashboard-react/src/theme/theme.ts`): the palettes are Night (`dark`) and Noon Ridge (`light`), with Instrument Sans and JetBrains Mono, and components must never branch on the theme name; all variation lives in tokens. Building with `VITE_NIGHT_SKY=1` sets the dark palette's `scene` token to the brand valley star field, which enables the `SceneBackdrop` crown layer plus the `ShootingStars` animation and retires the abstract background mesh for that palette; the default build ships a CSS-only night gradient with the mesh.

Dashboard localization uses Tolgee in `dashboard-react/src/i18n/tolgee.ts`.
All dashboard strings must use the `skulk` namespace through Tolgee's `t()`
function with an English fallback; do not use the `<T>` component. Runtime
translations are loaded from `VITE_TOLGEE_CDN_PREFIX` (default `/i18n`) with
the bundled English namespace at `dashboard-react/src/i18n/en/skulk.json` as
fallback. `VITE_TOLGEE_AVAILABLE_LANGUAGES` is a comma-separated build-time
language list; English is always included.

### Model Capability System

`GET /models/requirements` exposes advisory whole-model sizing and a complete
card-content digest from the same effective catalog/installed precedence as
`/models`. Missing KV geometry returns a null estimate. It does not reserve or
place resources; controllers must repeat identity and live compatibility checks.

Skulk now treats model capability handling as two layers:
- **Model cards**: persisted declarative metadata, including optional `reasoning`, `modalities`, `audio`, `video`, `license`, `tooling`, and `runtime` sections for refined model support. The `video` section declares audio-video generation truth (modes `t2va`/`fl2va`/`ref2va`, each implying one of `TextToVideo`/`ImageToVideo`/`ReferenceToVideo`; duration, fps and frame grid; canvas; audio output; reference limits; pinned lora/model_patch/embedding/graph_template companions, plus externally hosted `preprocessor` weights with a `role` and `license`, fetched with the card and read through `ModelCard.external_video_companions()`) and names no engine; video cards are listed by default and `SKULK_ENABLE_VIDEO_MODELS=false` hides them, like the image switch
- **Resolved capability profiles**: normalized runtime behavior contracts derived from the card plus conservative family defaults

This capability spine is the source of truth for model-aware reasoning defaults, prompt rendering, output parsing, tool-call handling, speech/TTS/STT metadata, and additive `/v1/models` metadata consumed by the dashboard.

### Installed model-card records

Complete canonical and staged artifacts carry a strict
`.skulk/installed-card.json` sidecar with the full card, exact artifact role and
owner, verification state, and SHA-256 file manifest. Sidecars are durable
installed truth; the central `registry.json` is a rebuildable index. Installed
generations load before registry access and remain usable without network
access while complete. A registry replacement is reported as an update and becomes
active only after its new generation commits atomically. With a model store,
the store's generation is the cluster's installed truth: every node reads the
store registry on each inventory pass and whenever its API lists models
(`record_store_installed_cards`), and places an alias the store holds with the
store's card. A launch reads it too, before the API resolves the card
(`API._load_launch_model_card`), and the master reads it once more before it
refuses a placement whose card differs from its own
(`Master._reread_store_for_placement_card`, bounded, only on a difference):
a launch seconds after the store takes a newer card would otherwise name the
older one and be refused by the store on every node. That holds for a node with a staged copy of another generation
and for a node with no copy at all; a custom card keeps its precedence. Nodes
that disagree about a model's card cannot launch it through each other, because
the master compares the card in a placement with its own. The store server
refuses a base request naming another signed card while it holds the current
one, so a launch from a node that has not read the store since an update cannot
put the older card back.

Signed registry-v2 cards may carry an exact `artifact_bundle` with a
repository-relative loader root, immutable required-file metadata, download
size, and content-derived bundle identity. Direct and store downloaders fetch
only that allow-list, preserve its layout, and fail on path, size, or upstream
object mismatch. Bundle identity is part of installed generations and store
keys, so aliases sharing one repository/revision cannot collide. V1 cards keep
their existing repository-wide tensor and pinned-GGUF behavior.

Canonical-store downloads can share files between signed bundles at the same
immutable repository revision. Reuse requires the selected member's exact path,
size and SHA-256 to match a currently registered file after hashing its bytes.
The store hardlinks verified members before calculating additional disk space;
failed links receive no capacity credit and use the ordinary download path.
Each bundle retains its own installed record. Deleting one alias only removes
its links, while another bundle's shared bytes remain available. This does not
change the 10 GiB reserve or permit automatic eviction from the canonical store.

The authoritative store host periodically reconciles node caches through
bounded `/store/storage` inventories and capability-bound range exports.
Inventory covers staging, direct-download, and configured read-only model
roots; a canonical identity counts as present only while its adjacent sidecar
and manifest remain complete. These inventories and transfer metadata never
enter State or the event log. Store deletion serializes with publication and
persists `.skulk/reconciliation-tombstones.json`; stale replicas and companions
owned by a deleted alias remain visible but cannot be imported until an explicit
store download completes and clears the tombstone. Signed
`v1/advisories.json` notices are warning-only and must never block downloads,
placement, active instances, or user-owned workloads.
Legacy association requires complete model bytes before sidecar creation, and
every staging eviction, purge, explicit delete, or generation replacement must
unregister the removed installed alias so offline model truth cannot outlive
its artifact.
The scheduled startup reconciliation delay reports `scanning`, and companion
generation recovery compares `owner_model_id` against current registry card
identity.
The internal `/imports` mutation rejects proxy-forwarding headers as well as
non-loopback peers. Store download callers may omit `registry_card_id` to select
the current card; explicit IDs remain exact-generation requests.

Approved Sovereign Library copies run from any node without entering Model
Store. After a store miss and before any download, `ModelStoreDownloader` asks
`API.library_source` for the approved card's copy, on this node or a peer
(`POST /store/internal/library-exports`), and `store/library_source.py` stages it
as evictable cache. The receiver verifies base files against the approved card's
bundle, and a companion's role, repository, revision and file against the card's
own selection. Workers started without an API use `peer_library_source`. Staged
Library copies carry `LIBRARY_SOURCE_MARKER`, and store reconciliation must skip
them (`fromLibrary`), or it would import the copy the Library already keeps. A
host that loads straight from its store keeps them in `SKULK_MODELS_DIR` like any
model downloaded there, never under the store root. An offered copy that fails must raise, never fall back to a
download. Reading a remote store's registry must not delay desktop replies. `api/sovereign.py` must not depend on the
local preservation host: only the managed Library lives there.

Store staging is reachability-aware (#657): "model not in store" (the
store answered) fetches via the store host, keeping the store the source
of truth; a store that cannot be reached at the transport level
(`StoreUnreachableError`, small probe budget, bounded poll-dropout
detection) falls back to DIRECT Hugging Face download on the node when
`allow_hf_fallback` is on, preserving revision/GGUF pinning. The expected
shape for store-unreachable remote members; a loud log cue elsewhere.
For signed cards, the store request carries the immutable card ID and the store
host independently validates the same signed, revision-pinned execution
identity before downloading. Signed publication authorizes repository code for
every registry provenance class; explicitly adding a pinned external card is
the operator authorization, and an installed card without a registry identity
keeps the authorization of the earlier release that shipped it.
The historical `model_trust` configuration, commands, events, and replicated
state remain inert rolling-upgrade compatibility surfaces. Authorization is
never a placement axis. Placement still
applies open backend preferences, locality, and capacity ranking adaptively, and
the store plus runner remain final enforcement boundaries.
Ordinary custom-card creation requires direct loopback, a direct
trusted-fabric peer (private LAN/CGNAT socket, no proxy-forwarding headers,
fabric-or-loopback browser Origin; how a LAN-browsed dashboard adds models), or
the authenticated operator gateway's write scope, and waits for its exact
ordered catalog mutation before acknowledging success. Exact pre-publication
qualification may instead use `SKULK_EXACT_CARD_QUALIFICATION_TOKEN`; only
`POST /models/add-card` and server-marked `qualification_only` custom-card
cleanup accept it. Cleanup supplies the complete original candidate and the
elected master requires exact card equality, so an older job cannot delete a
replacement under the same alias. The service path requires an immutable source
revision and cannot replace or delete any pre-existing non-qualification card; operator
installs never receive the marker. Adding the exact card authorizes its pinned
repository code. The elected master rechecks the service ownership precondition in its
serialized command order before emitting a card event. `PUT /config` rejects
deprecated `model_trust` snapshots; the historical approval endpoints remain
inert for older clients. Quick and exact placement commands are also compared
with the master's command-ordered card view immediately before placement,
closing catalog replacement and deletion races after API-side validation. An
executable installed card without a registry identity must pin its source
revision (error names the "installed model card"), and an installed
custom-card sidecar retains artifact truth without independently authorizing a
card whose durable custom TOML was deleted. The low-level `/download/start`
operator route likewise rejects any shard card that is not exact catalog truth.
Every separately hosted processor, vision-weight, assistant, MTP, or served
draft companion must carry its own immutable revision before download or launch.
Exact comparison ignores only `registry_snapshot_id`, which identifies the TUF
publication carrying an otherwise immutable card; every model, source, runtime,
artifact, and capability field remains load-bearing.
An
exact-card install succeeds only after the local
worker persists and caches the indexed event carrying that command's ID; card
equality alone cannot acknowledge a new request. Service cleanup has the same
command-correlated wait, and retained `qualification_only` installed sidecars
do not re-enter the catalog after cleanup. Signed-registry refreshes supersede
stale qualification entries in the master's ownership view.
The gateway records successful bearer validation in the internal ASGI scope,
not a caller-provided header. Config convergence carries `hf_token` over the
PSK-encrypted fabric (Settings broadcast, store-host formation, and join-time
bootstrap) so a token entered on any node reaches the nodes that fetch; an
absent-or-blank incoming token never erases a local one, writes stay atomic
mode `0o600`, and `GET /config` never returns the token.
A node that starts without skulk.yaml writes the installer's local bootstrap
store config (`write_bootstrap_config_if_absent`, store in
`SKULK_DATA_HOME/model-store`), so packaged and source installs both begin as
local bootstrap stores; `PUT /config` fills an enabled store's blank host and
path with the same defaults (`effective.model_store_defaults`), and with no
store, `POST /store/models/{id}/download` downloads onto the answering node
(`destination: node`). On cluster
formation, followers retry state-sync config bootstrap, receive the elected
master's routable store address, stop superseded local store servers, and
replace both API and worker store clients together. Do not let a fresh fleet
retain one independent store per node: that makes dashboard download and
placement perform repeated external downloads.

Model cards may pin qualified Hugging Face artifacts with `source_revision`, a
full commit hash. Metadata probes, direct downloads, model-store registry
entries, and worker staging must preserve that revision. Never collapse a
pinned artifact back onto mutable `main`, and never treat a staged directory
from another revision as a cache hit.

The external card registry is the curated catalog source. Provenance-stamped,
structurally valid cards are activated independently of runtime qualification;
qualification evidence governs verified and recommended policy. Each card uses a
content-derived immutable identity; signed provenance metadata does not alter
that identity. Skulk verifies its static TUF feed from the package-embedded
root, refreshes at most every 60 seconds, uses a hash-bound 30-day
last-known-good cache during outages. Skulk ships NO model cards: the catalog
is signed registry cards, installed cards (the model's own
`.skulk/installed-card.json`, or a detached record for a read-only root; local,
no expiry), and custom cards (final override; deleting one rebuilds the catalog
so the signed or installed card returns, or the model leaves). When the registry
and its acceptable cache cannot be read, the cached catalog is read without its
age limit ONLY to associate legacy installed artifacts that predate card
records; it is never listed or placed from. The per-node `--offline` flag and
`SKULK_OFFLINE` are accepted but ignored with a startup warning
(`warn_about_deprecated_offline` in `main.py`); a node without internet access
simply fails its registry refresh and downloads and keeps using installed and
cached models. A cluster-wide no-internet setting is tracked separately; do not
reintroduce a per-node switch. A node that never reached the registry, with nothing installed and no
custom card, has an empty catalog and logs a warning naming the remedies.
`/v1/models` `catalog_source` is `registry`, `installed`, or `custom`.
`POST /models/add` keeps `max_pipeline_split_layer` from the signed card for
the repository (exact id, else the strictest signed quant alias). Curated
cards live in the `foxlight-model-registry` seed (`seed/cards/`); card edits go
there, never into Skulk. Tests use fixture copies under
`src/skulk/shared/tests/fixtures/model_cards/` via
`src/skulk/shared/tests/model_card_fixtures.py`;
`test_skulk_ships_no_model_cards` refuses any TOML declaring a `model_id` under
`src/skulk/resources` (reference voices and the TUF root stay there).
`scripts/fetch_kv_heads.py` requires `--cards-dir` (for example the registry
seed). `model_id` may be an artifact alias while
`source_repository` is the byte origin. Signed registry publication authorizes
repository code for the exact immutable card regardless of whether provenance
is Foxlight, agent, or community. Explicitly adding a pinned external card is
the operator decision; when the caller omits a Hugging Face revision, Skulk
resolves `main` once before creating the card. An installed card without a
registry identity stays authorized by the earlier release that shipped it.
There is no secondary approval ceremony, and
registry vision cards follow the same entry-path rule while the MLX processor
path may enable repository code internally. Historical approval configuration
and state remain inert for rolling compatibility. Before download and runner
load, Skulk still verifies the signed card, immutable revisions, installed
sidecar, and artifact identity; deterministic identity failure is terminal for
the unchanged instance. Every separately hosted companion artifact (vision weights or
processor, MTP sidecar, assistant model, served GGUF draft, vLLM drafter, or a video
card's guide preprocessor weights) must carry its own full revision; companions in the base artifact repository
inherit `source_revision`.
TTS cards may declare `audio.voices`, optional ordered `audio.voice_catalog`
display/preferred-language metadata, optional checksummed bundled
`reference_profile` identifiers, and a validated `audio.default_voice`, which
the API applies only when callers omit `voice`.

**Compatible untested hardware remains eligible. We test to ensure, not to exclude.**

**Runtime compatibility and qualification:** model cards describe exact artifacts,
intrinsic capabilities and compatible engine runtimes. They must not encode a
list of the GPU models Foxlight has tested. Engine packages own genuine technical
requirements: OS/CPU ABI, helper instructions, compiled accelerator targets,
driver/runtime protocols and implemented operations. Nodes report actual runtime
and resource availability; placement matches those requirements with local
capacity and operator policy.

Qualification is append-only evidence about a tested artifact, engine build,
hardware, operation and workload. Missing, failed, stale-build or hardware-mismatched
qualification does not revoke otherwise valid engine compatibility. A positive
qualification does not assert that other hardware is incompatible. Qualification
may inform confidence and preference, never become a hardware permission list.
Every empirical record retains its original tested identities; unchanged
artifact/runtime inputs may reuse that evidence through an explicit provenance
association without inventing a new physical run.

Complete, structurally valid cards with accurate engine requirements can be
published independently of runtime qualification. Artifact integrity, repository
code trust and genuine missing dependencies remain separate checks. Missing
qualification for one capability must not prevent loading the model or serving
another implemented operation. When a runner gains an operation, update runtime
capability truth; never shrink intrinsic model truth to match test coverage.

Every engine change must preserve regression coverage for compatible untested
hardware, unqualified published cards, scoped failed qualifications and genuine
package/operation incompatibilities. Special native-engine paths must follow the
same compatibility rule as the general placer.

**Memory fit is configuration-specific.** Placement, reservations, context sizing
and the worker guard must use the same resolved actual engine and effective
weight/cache quantization settings. A card supplies artifact sizes and model/cache
geometry; stored weight quantization does not imply cache quantization or exact
resident allocation. Include mixed-precision layers, compression metadata, peak
workspace, context/concurrency, supported offloading and live usable memory. Count
optimization savings only when actually enabled. Bind the effective policy to the
placement; settings drift requires reassessment before load. A refusal describes
the assessed configuration and uncertainty, not permanent model/device eligibility.
Do not silently change the user's context/quality/concurrency constraints. See
[the normative contract](website/docs/engine-compatibility.md); effective-policy propagation and conservative unknown-layout fallbacks are documented there.

Model-specific sharding truth also lives on the card:
`placement.max_pipeline_split_layer` caps pipeline boundaries for architectures
whose tail layers reuse KV from earlier concrete layers. The planner adjusts
its proportional split before the ordinary per-node memory validation; the
worker rejection remains a final invariant guard rather than the first place
an invalid shard is discovered.

### Logging & Observability
Centralized logging uses a three-layer stack:
- **Structured JSON stdout**: When `logging.enabled` is `true` and `logging.ingest_url` is set in `skulk.yaml` (or dashboard Settings), skulk emits one JSON object per line on stdout (alongside human-readable stderr). Settings sync to all nodes via gossipsub. Configured in `src/skulk/shared/logging.py`.
- **Vector**: A local log shipper on each node reads Skulk's stdout and forwards to VictoriaLogs. Config at `deployment/logging/vector.yaml`.
- **VictoriaLogs + Grafana**: Central log storage and dashboards on the R720. Stack definition at `deployment/logging/docker-compose.yml`.

**Performance envelopes (adaptive concurrency, Phase 0):** the API node records one observation per completed generation into a bounded in-memory `PerformanceEnvelopeRegistry` (`src/skulk/api/performance_envelope.py`), keyed by `(hardware class x model x engine+backend x quant)` and bucketed by in-flight concurrency at admission, computing per-bucket p50/p90 TTFT, decode tok/s, aggregate throughput, and a knee estimate. A guarded stream tap (`API._tap_performance_envelope`) feeds it; aggregate views are exposed via `GET /v1/diagnostics/performance-envelopes` (+ `/cluster` fan-out) and the dashboard Performance tab. The explicit benchmark API retains non-identifying `serving_batches` and `in_flight_at_admission` truth for black-box qualification while ordinary generation streams redact all runner-attribution fields. Node ids and backend tags are always redacted. Observe-only (no behavior change), off State/event-log/telemetry gossip plane. It records only when the serving node's hardware is fully known and exactly one instance serves the model (conservative skips keep the data trustworthy). Later phases (static caps -> online refinement -> closed-loop) are gated.

### Tracing
Runtime tracing is a cluster-scoped debugging feature controlled by command and
event flow rather than a required env-var-only launch mode:
- `SetTracingEnabled` toggles tracing for new requests across the live cluster session
- `TracingStateChanged` updates `State.tracing_enabled` through the normal event-sourced apply path
- workers collect task-scoped trace sessions and emit `TracesCollected`
- each runner supervisor diverts `TracesCollected` into a terminal `TRACE_DATA`
  packet addressed to the API node that owns the task; trace payloads never
  enter the master's ordered event log
- the owning API waits for the instance's expected ranks, merges their payloads,
  persists Chrome trace JSON locally, and exposes both local `/v1/traces*`
  and cluster-browsed `/v1/traces/cluster*` endpoints

Cluster browsing is read-only in v1 and works by fan-out/proxy against reachable
peer APIs rather than through a central authoritative trace store.

## Mandatory Workflow Rules

These rules apply to every change. No exceptions.

### Work from `dev`, always

`dev` is the baseline for day-to-day work. Cut branches from it, open pull
requests against it, and read it whenever you need current truth:

```bash
git fetch origin dev && git checkout -b <branch> origin/dev
```

`main` is the release branch and trails `dev` by an entire release cycle -
routinely hundreds of commits. Anything read from `main` may therefore be
stale: file paths and line anchors, where a function lives, which subsystems
exist at all, and whether an architectural claim still holds. This is a
recorded failure mode, not a theoretical one - a planning pass was once
researched entirely against `main` and had to be redone when `dev` turned out
to be 305 commits and a minor version ahead, with a whole subsystem the
research never saw.

So: when a claim about this codebase matters, verify it on `dev`, and say which
branch you checked.

The one exception is the release cut itself: promotion pull requests from `dev`
to `main` are opened by maintainers. This rule restates, for agents, the
branching model already documented in
[`CONTRIBUTING.md`](CONTRIBUTING.md) - keep the two in step if either changes.

### Experimental code stays out of dev

Unproven, demo-bound, or design-in-motion work never merges to dev. It lives
on a long-lived `initiative/<name>` branch, deploys only to an isolated
cluster segment for validation, and merges to dev only after its acceptance
gate passes (a working demo, an explicit design sign-off, or both). "The code
is inert" and "nothing imports it yet" are not exemptions: if the design is
still moving, the code is experimental and dev must not carry it. Cutting the
initiative branch, deploying it to the isolated segment, and gating the
merge-back are part of starting the work, not cleanup afterward.

### User-outcome completion gate

Before implementation, state the intended user, starting state, public entry
point, and observable successful outcome. A component milestone is not a
completed product journey. Use the
[release evidence checklist](website/docs/human-release-qualification.md#user-outcome-evidence-checklist)
before claiming a feature is ready for users.

- Test onboarding from an unconfigured installation, using public instructions
  and the intended distributed artifacts. Existing internal credentials,
  pre-enrolled clusters, private wrappers, or staff-created provisioning files
  cannot establish self-service readiness.
- A prerequisite counts only if the intended user can obtain it through a
  documented, available path. Missing enrollment, permissions, provisioning,
  packaging, or deployment blocks the corresponding user-readiness claim;
  do not skip the journey because that prerequisite is unavailable.
- For cross-repository delivery, keep one owner-maintained dependency/evidence
  record in private `foxlight-docs`: each required component, accountable owner,
  exact artifact, merge status, deployment/distribution status, acceptance
  result, and blocker. Keep public PR summaries sanitized.
- Report implementation, source integration, deployment, and fresh-user
  acceptance separately. Green CI, an internal deployment, or a successful
  preconfigured demo does not imply customer availability.
- Component PRs may merge after their own acceptance gate passes, but must name
  remaining user-journey blockers. This does not relax the experimental-code
  rule or authorize deployments, spending, or tests on shared infrastructure.

### Documentation

- **Every API endpoint must be documented** in `website/docs/api-guide.md` with method, path, parameters, and behavior. If you add or modify an endpoint, update the docs in the same commit or PR.
- **Every release cut must update release notes** in both `CHANGELOG.md` and the public docs under `website/docs/`. One exception: the post-promotion bump of dev's `pyproject.toml` to the next version is not a release. Dev always carries the next version after a promotion merges to main, and that version's release notes are written at its actual cut, when `[Unreleased]` rolls over.
- **Every HTTP API endpoint must appear in the OpenAPI spec.** FastAPI auto-generates this from route decorators — ensure every HTTP route has `tags`, `summary`, and `description` set. Verify with `uv run python scripts/export_openapi.py` (output is gitignored but CI regenerates it). The Docusaurus build runs `gen-api-docs` to produce interactive per-endpoint pages from that spec. OpenAPI 3.x cannot describe WebSocket operations; every WebSocket endpoint must instead have a normative manual contract in `website/docs/api-guide.md` covering its path, handshake, client and server events, limits, close codes, and authentication or origin policy.
- **All public Python functions, classes, and methods must have docstrings** that are clear enough for generative documentation tools (docusaurus, pdoc, sphinx) to produce useful output. Describe what it does, parameters, return value, and any side effects.
- **All Pydantic models and their fields must have descriptions** via docstrings or `Field(description=...)` for anything non-obvious. These flow into the OpenAPI spec.
- **TypeScript components and hooks must have JSDoc comments** on exported interfaces, props, and non-trivial functions.
- **Architectural shape changes require updating both architecture docs in the same commit or PR.** Adding a new component (master/worker/runner subtype, etc.), pubsub topic, event/command type, state field, major API endpoint group, family adapter, KV cache backend, or environment variable means the human narrative at `website/docs/architecture.md` and the LLM-friendly fact-sheet at `website/docs/architecture-reference.md` get the corresponding entry. Drift here compounds — an out-of-date architecture doc is worse than no architecture doc.
- **Update CLAUDE.md** if you change architecture, add new topics/channels, or modify the build/test workflow.
- **Update CONTRIBUTING.md** if you change project structure, add new directories, or modify development setup.

### Code Quality

- **Production workload quality is the bar.** Optimize for reliability, debuggability, and correctness under sustained real-world workloads, not demo-only success or “good enough for upstream.”
- **Strict, exhaustive typing** — never bypass the type-checker. Use `Literal[...]` for enum-like sets, `typing.NewType` for primitives.
- **Pydantic models** with `frozen=True` and `strict=True`.
- **Pure functions** with injectable effect handlers for side-effects.
- **Descriptive names** — no abbreviations or 3-letter acronyms.
- **Catch exceptions only where you can handle them meaningfully.**
- **Use `@final` and immutability wherever applicable.**
- **Comments explain why, not what.** Every non-obvious decision, workaround, or architectural choice gets a comment explaining the reasoning.

### Handling Review Comments

Evaluate each actionable review comment on a 1–5 severity scale using a
Skulk-adapted version of the
[Hacken severity formula](https://github.com/hknio/severity-formula). Score
each comment across four metrics before deciding whether to act:

- **Likelihood (1–5)**: How likely the reported bug or regression is to be real
  and to occur on normal workloads if we merge without a fix.
- **Impact (1–5)**: How serious the consequence would be if the issue is real
  and reaches users, operators, or data.
- **Exploitability / Triggerability (0–2)**:
  - `0` = independent/common-path; any normal user or workload can hit it
  - `1` = semi-dependent; requires a specific configuration, authenticated user,
    or plausible but narrower setup
  - `2` = dependent; requires admin/operator action, privileged access, or an
    unusual orchestration chain
- **Complexity (0–2)**:
  - `0` = simple; obvious trigger or easy-to-understand failure mode
  - `1` = medium; needs some system knowledge or a narrower edge case
  - `2` = complex; requires deep system knowledge, rare timing, or advanced
    setup to trigger or even recognize

Use the following scoring process:

1. Set `likelihood_component = 0` when likelihood is `1`; otherwise use
   `0.5 * likelihood`.
2. Set `impact_component = 0` when impact is `1`; otherwise use `0.5 * impact`.
3. Compute `base_score = likelihood_component + impact_component - (0.2 * complexity)`.
4. If both likelihood and impact are `1`, assign severity `1` immediately.
5. If impact is `1`, assign severity `1` immediately because a no-impact issue
   is informational for review triage.
6. If `base_score < 1.0`, use `base_score` directly.
7. Otherwise compute
   `score = base_score ** (1 / (1 + (0.25 * exploitability)))`.

Map the final score to the review severity:

- **5 — Critical**: `score > 4.5`. Security vulnerability, data loss, cluster
  correctness failure, or production breakage. **Fix immediately.**
- **4 — High**: `4.5 >= score > 3.5`. Real bug, meaningful correctness issue,
  missing test coverage on a critical path, or substantial operational risk.
  **Fix in this PR.**
- **3 — Medium**: `3.5 >= score > 2.5`. Valid point with limited blast radius
  or a narrower edge case. Note it for follow-up, but do not fix it in the
  current PR unless explicitly requested.
- **2 — Low**: `2.5 >= score > 1.7`. Nice-to-have improvement, minor refactor,
  cosmetic inconsistency, or speculative concern. Do not fix in the current PR.
- **1 — Informational / Nitpick**: `score <= 1.7`. Style preference, wording,
  or clearly non-blocking observation. Do not fix in the current PR.

Only fix comments rated 4 or 5. Do not iterate on minor wording, style, or
speculative improvements from automated reviewers (e.g., Copilot). For every
comment rated 1–3, reply with the severity-based rationale for not changing the
current PR, note any follow-up when appropriate, and resolve the thread. Time
spent implementing low-severity feedback is time not spent on real work.

### PR Review Loop

Foxlight PRs are never opened as drafts. After opening or updating a PR, keep it
ready for review, check for merge conflicts and failing checks, and continue
watching review/check state until no unresolved review threads remain.
If a branch is not ready for review, do not open the PR yet.

PR descriptions, review replies, and validation notes must not include private
environment details such as IP addresses, internal hostnames or node names,
VPN/tailnet identifiers, local config keys or values, route workarounds, file
system paths outside the repo, credentials, or secrets. Summarize live-cluster
validation generically (for example, cluster size, test suite, pass/fail counts,
and behavior exercised) and keep raw environment details in private logs or
notes.

When working an open pull request, use this review loop until no unresolved
review threads remain:

1. Inspect the PR for new review comments, unresolved threads, and failing checks.
2. Evaluate each comment using the severity rubric above.
3. For severity 1–2 comments, do not change code; reply with the severity and
   concise rationale, then resolve the thread.
4. For severity 3 comments, note any appropriate follow-up, reply with the
   severity and rationale for deferring it, then resolve the thread.
5. Fix severity 4–5 comments with the smallest correct change.
6. Add or update focused tests for every correctness fix on a critical path.
7. Run focused validation before replying on the PR.
8. For every fixed comment, reply with the concrete fix and validation, then
   resolve the thread.
9. Never merge with unresolved review threads, including comments intentionally
   declined because of severity.
10. Repeat until there are no unresolved review threads, or stop and escalate if
    a severity 4–5 fix becomes ambiguous, validation fails, or the required
    change would sprawl beyond the PR scope.

### Before Every Commit

1. Run the pre-commit checks (type check, lint, format, test) as documented above.
2. Verify that all new or modified API endpoints are documented in `website/docs/api-guide.md`.
3. Verify that all new or modified API endpoints have proper FastAPI decorators (`tags`, `summary`, `description`).
4. Verify that all new or modified public functions have docstrings.
5. If the dashboard was changed, run `npm run test`, `npm run test:webkit` and
   `npm run build` in `dashboard-react/` to confirm its Chromium suite, its
   WebKit phone suite and production build pass.
6. Stage any files changed by formatters before committing.

## Testing

The real two-rank MLX composition test waits for child results under one 60-second
startup/execution deadline before checking clean exits. Spawn includes strict
schema imports. Its cleanup drains only its owned child ranks before removing
the rendezvous file; it never relies on `multiprocessing.Queue.empty()` as a
completion signal.

Tests use pytest-asyncio with `asyncio_mode = "auto"`. Tests are in `tests/` subdirectories alongside the code they test. The `SKULK_TESTS=1` env var (fallback: `SKULK_TESTS=1`) is set during tests.

## Dashboard UI Testing & Screenshots

### Building and Running the Dashboard
```bash
# Build the dashboard (must be done before running skulk)
cd dashboard-react && npm install && npm run build && cd ..

# Start skulk (serves the dashboard at http://localhost:52415)
uv run skulk &
sleep 8  # Wait for server to start
```

### Taking Headless Screenshots with Playwright
Use Playwright with headless Chromium for programmatic screenshots — no manual browser interaction needed.

**Setup (one-time):**
```bash
npx --yes playwright install chromium
cd /tmp && npm init -y && npm install playwright
```

**Taking screenshots:**
```javascript
// Run from /tmp where playwright is installed: cd /tmp && node -e "..."
const { chromium } = require('playwright');
(async () => {
  const browser = await chromium.launch({ headless: true });
  const page = await browser.newPage({ viewport: { width: 1280, height: 800 } });
  await page.goto('http://localhost:52415', { waitUntil: 'networkidle' });
  await page.waitForTimeout(2000);

  // Inject test data into localStorage if needed (e.g., recent models)
  await page.evaluate(() => {
    localStorage.setItem('skulk-recent-models', JSON.stringify([
      { modelId: 'mlx-community/Qwen3-30B-A3B-4bit', launchedAt: Date.now() },
    ]));
  });
  await page.reload({ waitUntil: 'networkidle' });
  await page.waitForTimeout(2000);

  // Interact with UI elements
  await page.locator('text=SELECT MODEL').click();
  await page.waitForTimeout(1000);

  // Take screenshot
  await page.screenshot({ path: '/tmp/screenshot.png', fullPage: false });
  await browser.close();
})();
```

### Uploading Images to GitHub PRs
GitHub's API doesn't support direct image upload for PR comments. Workaround:

1. **Commit images to the branch** (temporarily):
   ```bash
   cp /tmp/screenshot.png .
   git add screenshot.png
   git commit -m "temp: add screenshots for PR"
   git push origin <branch>
   COMMIT_SHA=$(git rev-parse HEAD)
   ```

2. **Post PR comment** referencing the raw image URL (uses permanent commit SHA so images survive deletion):
   ```bash
   gh pr comment <PR_NUMBER> --body "![Screenshot](https://raw.githubusercontent.com/Foxlight-Foundation/Skulk/${COMMIT_SHA}/screenshot.png)"
   ```

3. **Remove the images** from the branch:
   ```bash
   git rm screenshot.png
   git commit -m "chore: remove temporary screenshot files"
   git push origin <branch>
   ```
   The images still render in the PR comment because they reference the permanent commit SHA.

### Extension runtime ownership

`extensions/runtime_artifacts.py` reads signed runtime envelopes 2 and 3 without
importing plugin code. V2 retains its original shape. V3 requires 1–8 unique,
canonical `application_roots` names in the exact wheel inventory; a static graph
from them and launcher-provider distributions must reach every signed wheel.
All version/URL/extra/native-tag/hash/archive checks run before offline pip.
No package resolver or SDK import participates. Publish v3 capabilities only
after their hosts have this compatible reader; ordinary v2 installations remain
valid. Runtime IPC protocol and ordinary lifecycle HTTP routes are unchanged.

The CLI creates and serves Node on one event loop. API runtime entry invokes
extension startup; optional asynchronous on_stop hooks receive a shared thirty-second
shielded cleanup budget after discovery withdrawal. CapabilityReadiness is an
optional cached predicate covering discovery and new unary/stream admission.
Management-only API nodes gossip capability tags and empty withdrawals alongside
resource telemetry, without advertising inference backends.

The engine manifest also sets `LLAMA_SERVER_CUDA_MIN_REVISION`; both installation
and runtime selection enforce this packaging floor. Revisit it when advancing the
engine pin. For b12977 the floor is revision 0: its first packaging already
carries the NCCL and portable-CPU fixes that forced revision 1 of b10753.

The trusted steward extension facet reads the current intelligent-fabric mode and global
`SKULK_FABRIC_CAPABILITIES_DISABLE` kill switch through `ExtensionContext.steward_actions_allowed`. Proposal
collection and dispatch recheck it; private approved-action adapters must also
recheck it on every dispatch or retry. The callback supplies no approval evidence
or signing authority, and omitted callbacks fail closed.


External workload binding: `GET /models/requirements.required_capabilities`
exports the complete set used by core intrinsic capability resolution through
`get_model_required_capabilities`. Launchable `/instance/previews` entries expose
`card_digest` matching requirements canonicalization. Neither field replaces
API/master card checks or the final resource-derived `context_token_limit`.
Exact-instance creation does not atomically revalidate topology or backend/build
support; controllers must obtain fresh previews and recheck live target support
before submission and throughout readiness.


Managed-plugin setup is `skulk-plugin-service setup`, implemented by
`extensions/service_setup.py`; the node also runs it itself on first use through
`POST /v1/plugins/managed/service/setup` (`extensions/service_autosetup.py`). The
default scope is a per-user launchd agent or systemd user unit registered by the
owner with no elevation (`service_registration.register_user`); `setup --system`
registers a system service through the sudo helper. Both macOS scopes use
interactive scheduling so owner children and schema workers are not throttled
as background work. Run it as the existing nonroot owner.
Cached, empty-input unary metadata may declare `skulk.admission=metadata` on
supporting SDK owners. Those owners enforce one separate metadata slot while
stream media is active; Core keeps the control connections independent. Readiness,
descriptor fencing, deadlines and capability-owned authorization still apply.
Workload admission remains fail-fast; Core does not queue a signed request until
its proof expires or reuse stale model availability while generation is busy.
The verifier accepts only the exact prior generated macOS `Background` definition
for scheduling migration; unrelated unit changes remain refused. Setup journals
setup stages, preserves generated profile identity and copies exact qualified
runtime dependencies without modifying Skulk's environment. Its fixed local sudo
entrypoint `service_registration.py` must remain standard-library-only and execute
directly with `-I -S -B`; never import Skulk/provider packages as root. Only fixed
system unit registration and parent ownership belong there. Never expose this
helper to remote management or accept caller-supplied commands/unit contents.
System daemons run as the nonroot account; API, management, plugin and independent
cleanup lifetimes remain distinct. Test registration effects with isolated fixtures;
real system-service and reboot claims require explicit physical qualification.

`extensions/terminal_install.py` implements guided `skulk-plugin-service install-plugin`
over existing manager requests. Keep external trust/source prompts and hidden feed
credentials separate from generated IDs. Print resume identity before effects,
observe accepted operations after disconnect, and require explicit trust, staging
and activation consent. Provider configuration/preflight and paid approval stay
outside this generic installer. Test through real manager IPC and signed fixture
artifacts, including lost responses and explicit same-operation recovery.

Managed node setup checks use the optional provider-neutral `NodePreflightProvider`
facet and `/v1/plugins/{plugin_id}/nodes/{node_id}/preflight`. The plugin retains
nonbillable checks and enable/restart enforcement; core enforces explicit plugin
read authority and bounded safe responses.


Public setup files use the optional `NodeSetupProvider` facet in
`extensions/setup.py` and the read-scoped
`/v1/plugins/{plugin_id}/nodes/{node_id}/setup` route. The management provider owns
initial identity generation; the read returns only bounded public text artifacts
and observed revisions. Disabled children retain this facet. The dashboard uses
explicit downloads without changing credentials or granting lifecycle/spending
authority. Private values remain in the write-only credential path.


Installed plugins may ship a fixed optional signed `__setup__.py`, or a signed
wheel may declare a `setup` launcher under `skulk.capability_runtime`. The local
`skulk-plugin-service setup-plugin <managed-id> -- <setup-fields>` command delegates
through `extensions/local_setup.py` after complete current runtime verification.
The installer fence survives exec; disabled selection is allowed and lost retained
trust history is refused before constructor initialization. Keep setup prompts and
provider policy in the plugin. Do not expose this local entrypoint as an HTTP
command runner or accept arbitrary module/executable paths.


Nonbillable setup actions use the optional `NodeSetupActionsProvider` facet in
`extensions/setup_actions.py`. Installed nodes advertise `setup_actions_available`;
core exposes fixed form/start/observation/resume routes under `/v1/plugins` with
separate read/manage authorization. Actions declaring `requires_approval` also
require `plugins:approve`; resume preserves the original requirement even if the
current action changes. This permits protected setup, never paid proposal approval.
The managed adapter dispatches to the private
owner, which owns durable intent, reconciliation and background execution outside
the unary child slot. Dashboard reconnect only observes retained progress. Ordinary
forms cannot contain credential fields, and setup completion does not imply
preflight, enablement or paid approval. Public setup-file reads remain separate.


Installed plugin terminal management uses `skulk-plugin-service manage-plugin`
and either the archive's optional `__manage__.py` or the `manage` launcher a signed
wheel declares under `skulk.capability_runtime`. `extensions/local_setup.py`
shares verification and inherited generation ownership with `setup-plugin`, while
keeping entrypoints distinct. The plugin derives durable coordinates and owns its
fixed CLI verbs; core accepts no executable/module selector and adds no HTTP exec
route. Terminal commands run as the existing nonroot owner and cannot self-approve
paid effects. The independent manager remains available for owner/runtime recovery.


The dashboard's `auth/operatorSession.ts` implements the existing Ed25519 pairing
and rotating-token protocol for a browser on a protected gateway URL. Its access
panel reviews cluster identity, retains credentials only in module memory, serializes
refresh and injects bearer headers below RTK Query request metadata. It never replays
an API mutation after authentication failure. Session changes clear caches and plugin
drafts; explicit direct-host selection is required after a paired session ends.
Plugin grant administration refuses a presented paired bearer even on the direct
listener. Native relay inner TLS remains a separate transport, not a browser shim.

Managed owner proposal observations may include separate receipt reconciliation
(`ProposalReconciliation`): lifecycle state, journal read time, stale health/access
and a safe code. The provider owns exact receipt correlation; core only authorizes
read access and transports bounded metadata. Later confirmed absence never rewrites
submission uncertainty. Dashboard and terminal show the same facts without retrying
an effect or claiming inference readiness from resource state.


Managed proposal phase `acknowledged` records durable asynchronous controller
acceptance, before any claim of provider completion. The private owner validates
request correlation, preserves acknowledgement across restart and reconciles later
receipt state without replay. Core and dashboard transport/display this bounded
phase alongside independent cleanup observations.


Managed-plugin `uninstall` is a retained-state withdrawal through the existing
`RuntimeController`, using the same owner stop and selection journal as disable.
The selected lifecycle operation determines inventory's `uninstalled` flag, separately
from pending-operation progress. No extra supervisor or provider call is added.
Configuration, credentials, receipts and runtime generations remain available;
independent cleanup continues. A verified `select` or `activate` reinstalls explicitly.
An explicit purge (`InstallationRequest(action="purge")`, `DELETE
/v1/plugins/managed/installations/{plugin_id}`, `skulk-plugin-service purge-plugin`,
the card's "Remove uninstalled plugin") is the end of that retention: an
installation that is uninstalled, or that never selected a release, leaves the
inventory and its directory goes; a live installation or one with work under way
is refused unchanged. The dashboard classes an uninstalled installation as
uninstalled even though its stopped service is never observed and so reads stale.

### Managed plugin attachment observations

`GET /v1/plugins/host-network` is a read-only, plugin-read-authorized projection of
actual native control/data TCP listeners, local identity, transport and a
non-routing namespace fingerprint. `Router.host_network` reads live libp2p and
Zenoh listeners, including OS-assigned ports. It does not expose namespace
secrets, dial peers, select commands or restart inference. Provider-specific
secure tunnels and bootstrap remain in the private plugin.

Dashboard Steward presentations share an app-scoped `StewardControllerProvider`; Steward messages use existing browser-saved Chat history; per-conversation drafts remain transient. Replies are pinned to their originating conversation, and changing/deleting that Steward conversation cancels generation.

Ordinary Chat also pins asynchronous user and assistant writes to their originating history. Managed runtime cards retain release-installation and activation submission IDs outside the detail drawer, so dismissing or reopening it cannot erase an uncertain-operation fence.
view changes must not reset drafts, abort streams, or duplicate proposal decisions.
`useModalFocus` coordinates modal ownership and focus restoration. Settings drafts
survive Devices navigation; device and invitation operations are immediate and
pairing secrets remain transient component state. Storybook uses an isolated store
and an allowlisted asset fetch interceptor; gallery requests never operate a cluster.

## Documentation screenshot refresh

Use the live-dashboard workflow in `CONTRIBUTING.md` and
`SKULK_DOCS_URL=<authorized-dashboard-origin> node scripts/capture_docs_screenshots.mjs`.
The capture script blocks non-read HTTP requests and records actual dashboard
state. Inspect desktop and phone captures before committing; native operator-app
screenshots come from the app separately.

## Installed capability declaration discovery

Selected staged releases optionally carry bounded registration summaries for
capability purpose, version, operation digest, I/O mode and declared runtime and
credential prerequisites. Missing/oversized registration keeps installation
identity visible. The existing manager's read-only `installed_contract` request
checks an exact id@version/revision against current selected metadata and returns
one full descriptor (64 KiB bound). `ManagedServices.read_installed_metadata`
uses only the protected configured connection, without attachment, setup repair,
enablement or provider calls. `/v1/plugins/managed/capabilities` and the exact
per-plugin contract route require existing `plugins:read` authority; inventory
scope is the local API host, and installation, enablement, reachability and exact
live readiness are distinct. Steward's optional installed-metadata reader is
bound to the HTTP request and rechecks authority for each invocation. Provider
approval/lifecycle and allocated compute remain separate from these declarations.


Native image profiles use the single-host/single-GPU `stable_diffusion_cpp`
runner, with verified component hashes and private native-job ownership.
Native instances retain their stamped engine build across upgrades. Retained
package descriptors preserve source-specific cache paths; each instance verifies
its exact build before load independently of the default advertised on the node.
The runner prefers that cache over an inherited default, and restoring an older
build never makes it the default for new placements. Known pre-FLUX.3 builds
cannot serve the new FLUX.3 families; compatible untested hardware stays eligible.
Explicit operator builds keep the prior supported source/probe contract and
must still match the instance's exact measured build identity.

FLUX.3 Klein and Klein Base have distinct `flux_3_klein` and
`flux_3_klein_base` image profiles. Their pinned diffusion transformer,
Qwen3-VL-4B text encoder and FLUX.2 VAE use the existing native runner;
ordered edits accept up to ten references. Checkpoint cards carry their own
sampling defaults. The API forwards captions literally, including textual
bounding-box instructions, and does not silently invoke a prompt upsampler.
Model users can prepare full scene captions using any suitable language model.


MOSS Base and SFT use the `moss_image` profile with a pinned Qwen3.5-9B
text encoder, external `tokenizer` component and FLUX.2 VAE. Both expose image
generation with 50-step Euler/CFG 3 defaults and 16-pixel alignment; prompts,
including JSON layout descriptions, are forwarded literally. These checkpoints
do not advertise reference-image editing.

Native components may declare `tensor_format` and `parameter_count` to identify
serialized packing and logical weight geometry. FLUX.3 BF16 native weights load
directly. `flux3_diffusers` preparation verifies the complete shard index and
copies dense tensor bytes into a native-name cache. `modelopt_fp8` preserves its
per-output-channel scaling and reserves conservative 16-bit fallback residency.
`modelopt_nvfp4` preparation expands verified block-16 E2M1 weights and E4M3/FP32
scales to BF16; it does not provide an FP4 execution kernel. Original downloads
remain immutable. Derived caches use bounded reads/arrays, a disk-space check,
per-artifact locks, atomic receipts and output hashes checked on reuse. Placement
and worker guards budget effective precision rather than compressed download size.

`NodeResources.native_image_families` binds implemented families to measured
native build identities. Legacy probes inherit their recognized source's
implementations; custom backports may report a bounded `model_families` array in
`--skulk-probe`. Master placement, worker fallback and the runner apply this
implementation evidence independently of hardware qualification. Retained builds
remain eligible for families they implement, and compatible untested GPUs remain
eligible.

Qwen Image 2.1 and Turbo CUDA/Vulkan loads enable Flash Attention to reduce memory
pressure at the default 2048-square canvas. ROCm loads also enable it to avoid
observed native kernel-launch failures at that canvas.
SDXL Metal loads disable batched classifier-free guidance to avoid blank
outputs and enable Flash Attention at the default 1024-square canvas.
Native CUDA wheel assembly requires `GGML_CUDA_NCCL=OFF` for the single-GPU
image contract and to avoid an unnecessary host-library dependency.
The portable Vulkan workflow pins and hashes the LunarG 1.4.350.0 shader SDK,
records the compiled CPU instruction requirements, and bundles the Vulkan loader
with its copyright notice. Package discovery and managed-binary probing reject
hosts lacking required CPU instructions. GPU drivers remain host dependencies.
Native image teardown retains the producer handle through a 30-second graceful
wait and 15-second forced reap; its supervisor allows 50 seconds for cleanup.
Published installable builds and installed measured builds remain separate in
NodeResources. Candidate wheels grant no normal placement support; no CPU-only
native image lane is delivered. See the architecture reference and
`packaging/skulk-stable-diffusion-cpp/README.md` for preparation and build details.

The native image candidate build workflow covers Metal ARM64, CUDA ARM64/x86_64
(Linux and Windows), Vulkan x86_64 (Linux and Windows), and ROCm x86_64. Linux
compiler images are digest-pinned; CUDA embeds runtime/BLAS on Linux and bundles
transitive toolkit DLLs on Windows with an external driver, Vulkan bundles its
loader on Linux and uses the host driver/loader on Windows, and the ROCm
candidate records runtime libraries plus gfx942 code objects. Builds retain
component notices and nested payload hashes and remain unqualified until exact
hardware/model, loader and lifecycle gates pass. See
`packaging/skulk-stable-diffusion-cpp/README.md`.

Qwen Image 2.1 Vulkan loads also select 512-pixel VAE tiles with 25% overlap.
This avoids the tested device single-buffer limit at 2K and its expensive CPU
decode retry. Native teardown checks for an already-reaped process before
signalling its former group; the runner retains ownership until exit is confirmed.

Native image runners revalidate the exact installed package at model load when
their inherited environment predates installation. This cache lookup never
downloads and keeps model/engine preparation parallel while preventing a first-use
runner crash. Explicit binary overrides still take precedence.

Managed native image build identities include the executable and bundled runtime
file digests. Probes verify these bytes before execution and select the managed
library/code-object paths rather than inherited SDK overrides. Wheel descriptors
carry exact archive and expanded sizes, bounded at 3 GiB and 8 GiB respectively;
installation checks staging space for both plus a 1 GiB reserve. Legacy candidate
packages retain the earlier executable identity and conservative size defaults.

Metal native image instances keep parameters on their verified GPU to avoid
duplicated residency in unified memory. CUDA/Vulkan/ROCm retain CPU parameter
offload. Metal SDXL and Z-Image Turbo additionally use Flash Attention and
512-pixel VAE tiles with 25% overlap; SDXL uses separate guidance passes.
The tested Q8 SDXL and Z-Image default workflows stayed below kernel warning
pressure on a 16 GiB Apple host.

Native image wheel publication promotes selected qualified artifacts from a
successful candidate workflow run. The dispatch requires a filename/digest map,
verifies the originating workflow and source commit attestation, and publishes
those exact bytes without rebuilding; model/device qualifications remain separate scoped evidence.

Apple hardware inventory retains the generic `apple:apple-gpu` class and adds
the passively observed chip class (for example `apple:apple-m4`) when macOS
reports it. Missing chip observations add no exact class. Those classes preserve
tested provenance; native image package eligibility depends on actual OS/ABI and
compiled requirements. Compatible untested Metal devices remain eligible.

Native image placement requires one pipeline rank and one observed GPU; tensor
sharding or ambiguous multi-device install offers are rejected before preparation.
Base image downloads select every pinned primary-repository component, including
its VAE/encoders, while companions in other repositories use their own pinned
transactions. Dashboard native image requests own SSE responses so Stop closes
the stream and cancels the underlying command rather than only aborting an
unobserved non-streaming fetch.

Image downloads select every pinned file in the owning card's repository/revision
group, including a same-repository VAE. External groups retain the durable
`image_component` artifact role and the complete owning card; store approval
checks that exact source group. Store transfers verify declared sizes and object
identities, recover missing component files from partial caches, and exclude
unrelated quants/projectors. Direct-Hub fallback carries the same exact file
bundle, so store unavailability does not widen the download.

Native image package eligibility uses standard interpreter wheel-platform tags
before download/cache acquisition, alongside architecture, CPU instructions and
actual compiled GPU targets. Tested hardware is informational. The published
Linux wheels require glibc 2.35 or newer; musl
and older glibc do not receive install offers. macOS minimums come from the same
platform-tag check. Manual extraction never bypasses the ABI eligibility gate.

Native SDXL image cards expose `image.unet_structure` (API `unetStructure`) for
nonuniform module output channels and boundary convolutions. Generic dimensions
are their module count and maximum output width; no text KV or image splitting
is inferred. Registry publication rejects missing/provisional SDXL geometry.

Exact scoped image generation uses `POST /v1/instances/{instance_id}/images/generations` and `ImageGeneration.target_instance_id`. Every assigned rank must match the caller's persistent installation allowlist; target loss fails without replica fallback. JSON/SSE response headers identify the exact instance.


## Managed vLLM first-use runtime

`provisioning/vllm_runtime.py` consumes three SHA-256-pinned runtime recipe wheels
(CUDA 12.9 x86_64/aarch64, ROCm 7.2.3 x86_64). They bind upstream vLLM 0.32.0,
complete hashed binary dependencies, and managed Python 3.12.13. The upstream
vLLM wheels are mirrored without modification. Runtime environments stay separate
from Skulk and model weights, keyed by the complete recipe digest.

Node facts expose `vllm_installable_builds`; the observed
`vllm_managed_variant` binds installed tags to the verified recipe even on a
mixed-vendor host. Explicit backend selection chooses the corresponding
visible GPU variant. Backend derivation marks installable tags
on demand, separately from installed backends. Existing `NodeResources.engineBuilds`
and `onDemandBackends` carry installed identities and readiness;
`installableEngineBuilds` separately binds recipes available for first use.
`InstallEngine` serializes and shares installation, holds load until completion,
publishes fresh resources, and gives every waiter a named failure on error.
Cross-process file locks, staged adoption, hash/version/GPU checks and cancellable
subprocess groups protect first use. The child runner resolves completed cache
paths independently because it may start before the worker installs the engine.

Startup only wires a completed cache, so restarts need no network. Explicit
`SKULK_VLLM_BIN` runtimes win; opt-out and management policy prevent new
downloads. `install.sh --with-vllm` eagerly invokes the same provisioner. Build and
exact-byte promotion live in `.github/workflows/vllm-runtime-wheel.yml`; source
recipes and lockfiles live in `packaging/skulk-vllm-runtime/`. Publication is
append-only and qualification never becomes a tested-hardware allowlist. The
runner's `--kv-cache-dtype auto` keeps the full-precision shared estimate; new
compressed cache modes need explicit runner and admission support. A shared
3 GiB minimum runtime reserve covers cold compilation in placement, worker
admission, context sizing and server memory allocation. Native MTP adds a
geometry/concurrency/depth workspace estimate independent of weight precision;
`EngineMemorySettings.vllm_max_concurrent_requests` binds node advertisement,
placement and worker admission to the same sequence cap as the runner. The
text runner disables unused encoders with `--language-model-only` without
shrinking model modality truth. See
[the vLLM runtime guide](website/docs/vllm-engine.md) for user setup and prerequisites.

### Native MLX video runner

`mlx_video-metal` uses `worker/runner/mlx_video` and the existing serial served-dispatch loop. Each job runs in a separate process group with bounded JSON progress, cancellation and parent-death reaping. The `InstallEngine` worker binds an exact published build from `provisioning/mlx_video.py`, installs all locked binary dependencies offline in a versioned runtime, verifies installed code against trusted archive bytes and probes Metal before publishing resources. Engine wheels live in `packaging/skulk-mlx-video`; candidate attestation and exact-byte promotion use `.github/workflows/mlx-video-wheel.yml`. Weights remain separate immutable selected packs, exposed through a local member-only view; missing Gemma 4/projections/tokenizer/quantization/VAEs fail before loading, with Hub access disabled. Native HQ uses the pinned Res2s pipeline; Comfy sampler overrides are refused. No tested-hardware allowlist is introduced. Video remains single-host, and measured model fit/phase profiles are separate acceptance requirements; the common memory guard is preserved.

LTX advanced requests carry explicit source-audio, retake/extension and timed-local-prompt controls. `shared/models/video_support.py` filters request placement by the exact installed engine protocol without requiring hardware qualification. `worker/runner/video_input.py` is the standalone bounded PyAV preparation source bundled in the owned native wheel and executed by the selected Comfy interpreter; `video_input_process.py` owns deadline, cancellation and descendant cleanup. Normalized source audio is frozen in both sampling stages and its waveform supplies audible output. Native timeline operations bind upstream probing to fully decoded worker facts, so no host ffprobe is required. New controls remain absent on baseline JSON jobs for immutable v0.1.0 compatibility; advanced support is bound to published wheel features. Published Comfy extension features `retake` and `extend` enable source-bound temporal video/audio masks. Retake and Dev extension use one full-resolution pass; distilled extension uses two passes and restores full-resolution source latent context before refinement. Each VAE uses its own causal clock. The owned nodes restore unchanged decoded source frames and normalized PCM before lossy container encoding; they never mutate cached input tensors. The worker verifies the complete source and bounds both source and output decoded pixel volumes to 2 GiB. Exact instance-build checks and startup node-schema checks keep older sampler-only extensions from offering editing.


Model metadata projects Union preprocessing under `union_guides`, separate from ordinary ControlNet `guides`; each offer binds to its explicit request contract.

LTX Union control uses the selected `union_control` IC-LoRA only in the distilled base stage. `VideoUnionControl` separates prepared guides from native Comfy Canny, SDPose/RT-DETR and DA3 preprocessing; preprocessor weights remain selected companions. The worker fully decodes and bounds an exactly aligned control video before the graph loads it. Output dimensions use a 128-pixel grid because the half-resolution stage carries a half-size reference. The owned `SkulkLTXUnionGuide` validates the actual loaded adapter metadata and delegates dilation, masks, causal positions and attention entries to pinned Comfy. Guide tokens are cropped before upscaling; the original transformer performs refinement. Union capability derives from the selected LoRA companion without a redundant persisted card flag. Card truth, issued feature builds and hardware qualification remain separate; unpublished candidates and old instances add no Union execution eligibility.

Comfy timed scene prompts require an exact issued extension declaring `prompt_relay`. The encoder measures text columns using the placed Gemma4 tokenizer, encodes the combined global and local text once, and retains a positive-only constant through conditioning. Video text attention applies the fixed native-compatible soft Gaussian profile on actual surviving query coordinates; start tokens, global text, connector registers and appended guide rows remain free. Audio uses the complete prompt without temporal routing. Each base, spatial-refinement and temporal-refinement stage binds its own actual grid. Query chunks bound temporary bias storage to 32 MiB while retaining Comfy's original projections, all-head normalization, position handling, gating and selected attention kernel. Cloned object patches and forward-scoped context restore original methods and clear job tensors after success, failure or cancellation. Each query chunk honors Comfy's normal interrupt flag, including its BaseException cancellation path. Candidate source alone creates no installation offer or hardware qualification.

The Comfy source-audio bridge encodes through a shallow VAE view with `crop_input=False`. This disables the pinned wrapper's generic 4096-sample spatial crop on audio's time axis while sharing the selected weights and managed placement. The cached VAE and normalized PCM are unchanged; the source encoder retains its complete causal timeline. Immutable issued wheels retain their original behavior; a new candidate becomes installable only after exact-byte publication registers its descriptor.

Native rendering and media preparation share `utils/process_groups.py`: observe exit with `waitid(..., WNOWAIT)`, stop descendants before reaping the session leader, and refuse to signal an already-reaped numeric identity. Darwin EPERM is ignored only when no live group member remains. Actual cleanup errors propagate without retaining private protocol files.

Native v0.2.1 decode observation is bundled from `worker/runner/video_observability.py`. It announces the actual decode-and-save boundary and disables the decoder's verbose-only allocator reset, preserving encoder/sampling/decode peaks across the complete render. Telemetry-only engine changes still require a new immutable published wheel. The wheel workflow watches both standalone bundled helper sources for candidate assembly and isolated validation.

Native staged memory admission uses `shared/models/video_memory.py` for selected encoder/connector versus remaining-pack weights, common overhead and conservative unknown-layout fallback. `worker/runner/mlx_video/memory.py` reads bounded tensor headers and admits request geometry, joint sampling (including silent output), source buffers and decoder workspace against the same reservation and live GPU-wireable memory. `runtime.video_memory_budget_bytes` raises only the reservation for larger workloads and is omitted when absent to preserve installed-card authorization projections. The supervisor sets only the checked existing `LTX2_VAE_DECODE_BUDGET_GB` after sanitizing inherited tuning, refuses an over-budget minimum conv tile, and reaps on live pressure/RSS or an over-reservation result peak. These are estimates and pressure backstops, not a hard Metal quota; qualification remains separate from hardware eligibility.

### Library recovery kits

The existing `PreservationHost` also owns portable kit export and whole-closure
restore. `preservation_uploads.py` separates bounded resumable binary ingress
from JSON controls. `preservation_live.py` coordinates the known byte worker’s
verified isolated home with the actual ModelStore owner; one nested generation
and one durable index commit precede receiver custom-card admission. Explicit
retry verifies an already committed exact closure; existing aliases and deletion
tombstones remain protected. `preservation_provenance.py` retains matching offline
registry evidence and reuses recovered original cards without rewriting signed
bytes. Installed-card discovery follows indexed nested generations, while hidden
unindexed staging remains ineligible. `/preservation/kit-uploads` and `/kits/{job_id}`
provide operator-gated byte transfer, separate from SDK envelopes. The 24-hour
active-worker watchdog kills only the owned process; EOF, cancellation and
uncertainty retain the journal’s established semantics. Public sharing and public
capability distribution remain separate component surfaces.

The normal base, model-companion and sidecar path resolvers consult the committed
local recovery index before legacy directory names. They verify the indexed
installed record without constructing a second store owner; hidden unindexed
staging never becomes a loader candidate.

Public preservation mirroring uses separate public archives and owned data-only
workers (`preservation_sharing.py`), without runtime-card admission. Two serving
slots are separate from the ordinary byte queue. HTTP/BitTorrent sessions require
explicit reviewed participation, stop on Core loss/restart, and never auto-replay.
See both architecture documents and the API guide for limits and artifact routes.



Stopped public-import and sharing jobs expose an explicit temporary-work inspection
and cleanup path (`preservation_work.py`). The host excludes queued tasks and
owned processes, pins private directory descriptors and checks durable device/inode
custody before bounded logical-size inspection. Removal quarantines the exact
directory before symlink-safe deletion and remains retryable after a crash.
Legacy work needs its matching host-authored request. Cleanup drains despite
caller cancellation; history retirement retains jobs until their work is gone.
It retains all archives, installed models, signing keys,
kits and torrent artifacts; it never replays participation.

### Comfy LTX detailing

LTX-2.5 Comfy DFR uses the selected pixel-spatial IC-LoRA with generated
keyframe carry between base and spatial refinement. An explicit optional temporal
x2 pass requires its pinned latent upscaler, doubles frame density and conditioning
FPS together, and freezes the existing audio. Request admission checks selected
companions and modes independently of hardware qualification. Image-conditioned
DFR retains the stock-node path. Text-only DFR requires a placed issued extension
advertising `dfr`; unknown/base-only builds are refused before dispatch. The owned
`SkulkLTXAddGeneratedKeyframes` bridge supplies a compact float32 five-dimensional
sampling mask after upsampling removes it, preserves existing image/guide masks,
and delegates token/conditioning creation to the pinned stock node. If anchors
occupy every default detailing candidate, it selects one interior pixel in the
largest free gap (earliest on ties); a fully occupied canvas is refused. Samples
and metadata remain intact, and input masks are cloned. Schema readiness and
archive-member checks require the bridge for a build advertising that feature.
Candidate source alone creates no issued build or installation offer.


Comfy workflow extensions use immutable Foxlight wheels through `InstallEngine`.
Node facts distinguish compatible overlay offers from archive-verified installed
payloads without hiding the installed base backend. New LTX placements bind the
exact Comfy/torch/payload identity; existing instances retain theirs. The runner
uses only that verified wheel's custom-node root, disables bytecode and unrelated
custom/API nodes, checks node schemas before readiness, and tears down failed
probes. Each issued descriptor retains its own source pins. Candidate wheel
assembly and tensor checks do not grant model or hardware qualification.

### Comfy Motion Track media

Motion Track is a distinct single-stage LTX workflow. `shared/types/video_motion.py`
validates bounded version-one trajectory media and strength-only task controls.
Coordinates use `application/json` data references on the existing verified
reference-media plane; replicated state and events contain only media metadata.
Both API and worker check the complete requested timeline. The exact selected
adapter and issued engine feature are required independently of qualification.
The managed wheel draws the pinned BGR trail format one high-resolution frame
at a time, with cancellation between frames and a bounded retained guide. The
full-resolution base applies its opening image and half-grid IC-LoRA guide, then
crops guide tokens before ordinary tiled decoding; it has no spatial refiner.
Existing Union/H3 and retained older engine builds keep their own contracts.

Motion Track admission resolves canvas defaults before dispatch, independently of opening-image delivery. The Core and independent wheel retain byte-identical pure geometry policy, checked by the package tests. Retained guide pixels and transient trained-resolution raster/overlap/resize workspace have separate bounds. Single-stage offers publish their own frame mode and eight-step defaults, and do not require an unused spatial upscaler.

Masked inpainting uses strict `VideoInpainting` source placement, distinct from
temporal editing. Source dimensions belong to decoded worker facts; requests
carry only nonnegative offsets on an explicit bounded canvas. Intrinsic pack
support derives from the named `inpaint` LoRA without a persisted duplicate flag.
Capability projection and placement require an exact issued `inpaint` engine
feature; a candidate alone supplies no execution authority. Hardware qualification
remains separate from this code compatibility check.
Native runners refuse this unavailable workflow before reading weights, and
Comfy planning repeats the issued-build guard before constructing a graph.

Inpainting preflight uses the selected interpreter's bounded media helper to
measure complete source/mask geometry and verify their native frame clock. Still
masks alone broadcast; video masks are complete, silent timelines. The worker
checks offsets and a combined 16-GiB cached pixel/audio/latent plus framewise
pyramid reservation before Comfy constructs full image batches. This bound is
separate from model weights and sampling memory, with no hardware allowlist.
Legacy helper requests retain their exact reply shape; only inpainting reports
new private measured dimensions.

The issued extension supplies strict source placement, area-mask preparation,
framewise native Laplacian blending, actual factor-one adapter metadata checks,
and frozen causal reference audio. The eight-interval base appends its guide,
crops it before tiled decode and blends at half resolution. Lanczos pixels are
re-encoded for the two-interval Euler refiner, which shares the LoRA and frozen
audio but does not append another source guide. Both stage contexts use the
native SDR green cue. A full-canvas opening uses JPEG18/strength0.7 at base and
uncompressed strength1 at refinement. Normal output, progress and cancellation
lifecycles apply; startup verifies all advertised node output contracts.




Preservation's I2P HTTP pilot uses the same known metadata/byte worker and durable
journal. `I2PSourcePolicy` binds an operator-selected numeric loopback proxy and
I2P-only metadata locators to the original source identity; it stays private and
is persisted before membership. Every protected job rechecks that exact policy
and grants no direct/peer fallback. Exact receiving plans retain the proxy and
finite byte/deadline controls across explicit resume. Network locations are
unsigned hints; original cards, envelopes, TUF/model/registry/code authorities and
complete companions stay unchanged. Installing/opening Core starts no I2P router
or sharing. External proxy software remains operator-trusted; schema availability
and source integration are not anonymity, full UI delivery or broad qualification.

Core also owns followed source discovery through `store/discovery_host.py` and
`api/discovery.py`. Stock TUF-authenticated listings, source-root history and
last-good evidence stay in the preservation owner's protected local cache.
Search is local, off the event loop, and does not expose queries or inventory to
suppliers. The typed metadata-job table shares the existing exclusive journal
owner, while retaining a separate client namespace and four-slot metadata queue.
`store/discovery_worker.py` runs through the known source/frozen preservation
entry, with no archive/signing-key placeholders, model-store mutation or serving.
The parent retains serialization through actual worker stop, limits output and
deadline, and drains local IO before releasing journal ownership. Parent EOF
ends the child; restart records interruption without network replay.

Discovery outcomes remain pending until request cleanup finishes and the source
queue is released. The terminal receipt follows unlock without an await, so
source withdrawal after observed completion is immediate. Failed cleanup records
interruption rather than a premature success.

First-contact source-file trust authorizes discovery only. Selecting exact
source/entry/manifest and explicitly accepting that source's model-reference keys
can create a validated metadata-only invitation upload. The ordinary receiving
and Restore paths still own weight verification, complete companions, original
cards/proofs, registry assurance and code consent. Metadata permissions do not
become model-supplier/download grants. Source listings and private queries are
not replicated on cluster topics or treated as runtime model cards. Standalone
source following/cache interchange/search remain usable without Skulk.

Preservation peer discovery uses the optional standalone IPFS/IPNS adapter with
Core-owned `PeerHost`/`PeerWorkerRequest` supervision, separate from fabric P2P.
The operator explicitly acquires pinned Kubo 0.43.1 through Core-owned durable
setup (`peer_install_host.py` / `peer_install_worker.py`) or supplies a qualified
existing runtime. Setup is separately consented, grants no peer access, verifies
actual managed bytes and interrupts without replay after restart. Private/public receive
profiles never serve blocks. Source metadata still passes stock TUF; model
references keep independent exact-copy keys, registry evidence and code consent.
Known/frozen worker lifetimes drain actual native groups on stop/EOF/shutdown;
restart does not replay network effects. See `website/docs/model-preservation.md`.

Portable `.foxhandoff` model/source files keep original signed references and
untrusted contact drafts. The Core `peer_share` kind uses a fresh job-owned mirror
lease through `PeerHost`/`PeerWorkerRequest`; native upload monitoring runs
independently of byte preparation, and the shared runtime gate stays held until
actual group drain. Stop/restart never deletes copies or replays serving. Native
cache cleanup is explicit. The bounded handoff response byte plane retains only
an export hash in job controls; independent model, registry, code and network
checks remain unchanged. See the API and architecture contracts.

The retained receiving invitation preview projects its original local
`receiving` policy, including the exact numeric I2P proxy and limits. This is
read-only control metadata, omitted from fresh invitation inspection; it does
not enter signed portable evidence or renew the explicit Resume grant.


### Persistent preservation mirrors

`store/mirror_host.py` owns one managed public mirror alongside finite preservation
jobs. Its strict `mirror_contracts.py` and operator-gated `api/mirrors.py` keep
separate permanent job history in the existing exclusive journal. Every new
operation binds current policy; caller paths/commands/signers are never accepted.
Local public-copy intake pins the accepted archive descriptor and original keys,
rechecks every member's terms, and preserves cards/extensions, original signatures
and required companions through the public standalone verifier. It grants no
registry/runtime authority or serving.

`mirror_worker.py` is another known source/frozen preservation family. It reuses
the released standalone controller/retention/grant/prune primitives and validates
policy under the actual service lock. `mirror_process.py` bounds the observation
pipe and retains an unreaped process-group leader until actual worker/native
shutdown. A bounded per-worker control executor drains independently of saturated
storage effect slots; private disk cleanup stays owned until it finishes.
Native policy uses the qualified Core executable and reviewed peer
settings in independent mirror custody, never the receive-only cache. HTTP opt-out
binds no HTTP listener. Activity counts include preparation/drain, not reachability.
The fixed outer worker selects the public core's direct native adapter; daemons
and command helpers stay in that group without a nested Python launcher. Group
confirmation precedes leader reap; a real drain timeout retains ownership.
Successful Stop retry finishes retained task/request cleanup and clears the
resolved Stop error without replaying a byte or network operation.
Failed close attempts may retry owner cleanup after recovery; successful closes
remain idempotent and a closed owner never admits new sharing.
The preservation host starts cancellation of existing finite jobs, mirrors,
discovery and native peers concurrently before waiting for storage cleanup.
One stalled/failed owner cannot defer another owner's initial withdrawal.
The complete host close is owned and shielded through storage/journal release;
caller cancellation cannot abandon it, and failed close may retry after recovery.
Normal worker exit, Stop and shutdown retries share drained-owner/request
reconciliation. Shutdown recovery retains approved resume intent without a Stop.
The Node lifetime closes its current store after the node task group exits,
shielding actual owner drain from signal or parent-scope cancellation. Approved
mirror intent is retained before event-loop teardown.

Only explicit `LibraryHost.resume()` at node start can resume prior running intent with the
same Core-approved exact unexpired standing grant. Reads/constructors, finite
runs and grants alone do not start sharing. Core close drains while preserving
only prior standing intent; user Stop clears it before signalling, drains network
work before the disk pause write, and retains filesystem ownership through client
cancellation. Unavailable storage still has Core's durable Stop fence.
Core close drains actual controllers before waiting for unrelated cancelled
model cleanup; that cleanup retains filesystem and journal ownership.
All mirror-worker withdrawals begin concurrently, including a controller started
after kit preparation. A failed preparation drain cannot leave that controller
unsignalled; failed owners remain retained for a later close/Stop retry.
Budgets, original evidence and operator-only deletion survive restart. Current public PMF
transport still refuses; PMF kit/recovery and standalone Skulk-free use retain
existing scope. Public Library 0.14 invokes persistent controls and the retained
kit actions below; the new pending-copy recovery action needs updated Library
negotiation.

Exact selection/review routes use the mirror's signed records and accepted keys,
independently of original import receipts or pagination. Page labels are small
previously authenticated immutable facts filled by one bounded/coalesced probe;
they never hide current custody or substitute for payload verification. Complete
member-term review refuses above 48,000 encoded bytes and opens no weight objects.
The `prepare_kit` mirror kind reuses the standalone core in the known worker and can
coexist with the controller. An enrolled output descriptor precedes any byte
work. Root kit copying uses a child control so subsequent full-content sealing
remains cancellable. Only the final worker seal and actual process drain can
publish `MirrorJob.kit`; interruption retains private/ineligible preparation.
`mirror_kits.py` stores local file/directory fingerprints and content digests,
while descriptor-owned range downloads do no full-byte hash in GET and cancel
on Core close. Explicit exact-job removal quarantines only that known output,
refuses unexpected/replaced entries and retains restartable removal intent;
constructor/restart never deletes it. Retained models and source/registry/code
authority are unchanged. Raw kit transfer remains outside SDK JSON envelopes.

The separate `recover` kind reuses standalone 0.19 offline pending-completion
verification in that same owned worker. It requires a stopped controller and
exact reviewed model/policy, clears host sharing intent before checking bytes,
preserves block/pin/accounting and original signatures/card/companion closure,
and never fetches, re-admits removed data or deletes partial files. Accepted jobs
survive client loss; Core restart records interruption without replay. Clients
negotiate this action independently through the request/job kind enum.

The configured preservation host owns managed Sovereign Find. Its
`/preservation/find` route delegates a bounded set of controls to
`store/sovereign_find.py`. The managed Library has its own journal and
does not confer desktop access or sharing authority. An older host keeps
catalog search. The local desktop exchange in `store/sovereign_desktop.py`
uses private same-account files. A revocable grant binds the installation,
cluster and Library independently of permission to launch Skulk.

Only a direct loopback operator can review `/store/sovereign` and request
`/store/sovereign/place`. The placement service in `api/sovereign.py`
rechecks the grant and exact selection. Under the transfer lease,
`store/sovereign_library.py` requires either a current registry match or
explicit approval of a locally signed, exact text bundle. Only the latter
uses an ordered custom card and it cannot replace a different card.
A signed owner selection can bind a pinned assistant, MTP sidecar or draft.
The host verifies each member and publishes the complete generation through
one store index update. Conflicting aliases or missing companions block it.
Both paths require verified files and enough space for each file that could not
be cloned. A Library grant never grants repository code permission.
The normal placement path decides admission. Repeated requests observe
the existing command, and only live runner state establishes readiness.

Sovereign sharing on the persistent mirror: nullable upload caps; `intake`
decisions keep the core `IntakePolicy` under the grant; `offer_public_copy`
admits a covered new public copy with stop, retain (`admitted_by: intake`),
resume and no new grant, never while paused/left or for private copies, and an
operator Stop on any step aborts it. Announcements need a recorded disclosure.
Withdrawals are advisory unless the operator-only `follow_withdrawals`
configuration turns following on. Receive plans carry `member_terms`; `preservation_terms.py`
checks exact `accepted_terms` and records the core `TermsAcceptance` before
download.

The existing stock-Kubo CI conformance step also exercises `test_mirror_native.py`
with synthetic complete recovery, native-only startup and precise descendant
checks after abrupt worker loss. No physical fleet or public privacy qualification
is implied by those local configured-runtime cases.


### Managed declaration metadata bounds

`extensions/managed_limits.py` separates rich declaration metadata from ordinary
calls: one managed application may declare sixteen capabilities, descriptions
and exact selected contract reads use 512 KiB response envelopes, and an
individual selected descriptor is bounded to 256 KiB. Signed runtime metadata
uses a separate 512 KiB bound consistently through download, review, staging,
recovery and installed inventory. Catalog and registration summaries accept
sixteen declared operations. Ordinary invocation frames, settings, credentials,
manager requests and binary media retain their own existing limits.

One owner may report at most sixteen application nodes and 128 total capability
contracts, within the discovery byte bound. Refresh refuses an oversized
aggregate before reporting availability and withdraws readiness until a valid
inventory returns. Discovery, dynamic dispatch and host callbacks share this
aggregate bound, preventing a ready owner whose contracts cannot be dispatched.

Expanded SDK manifests require a compatible Skulk 2.0.3 reader. Deploy readers
before publishing larger signed records; declared contracts and successful
metadata verification do not establish live provider readiness or authorize
execution. Legacy descriptor revisions and signed identities remain unchanged.

Catalog protocol 3 carries the expanded identifier count at the separate
`catalog/catalog-v3.json` address. Protocols 1 and 2 keep their original eight
identifiers, and the publisher maintains a signed legacy `catalog/catalog.json`
projection. Version filtering follows whole-catalog validation, so a release's
version requirement cannot protect an older catalog parser. Updated built-in
Store readers prefer v3 and fall back only on an initial 404 before accepting
it. Invalid signatures, malformed data and other failures never downgrade.
Acceptance atomically switches the source and retains both histories; a v3
revision below the accepted legacy revision is refused. Restart, a failed
retained-document write or returning from a private catalog cannot restore
legacy fallback. Introduce both catalogs using existing releases, deploy the
reader, then publish expanded releases.

Native-aware catalogs use protocol 4 at `catalog/catalog-v4.json`, signed over
`skulk.catalog/4\0` followed by canonical catalog claims. Native entries retain
runtime protocol 5, release protocol 3, the full managed/2 manifest revision,
the exact kernel source/version and profile cohort, and all declared processing
domains (`local`, `private_site`, `external`). Installation compares these
facts and the callable and management summaries against the independently
verified runtime. An older listing cannot describe a runtime-five application.
These facts establish discovery and consent, never caller or execution authority.
The same authenticated binding is retained in release reviews for recovery,
so catalog, retry/finish, direct-source and terminal consent can present the
processing locations and full declaration and ABI identities before acceptance.
The built-in reader probes v4, then v3, then the original catalog within one
bounded request. Only a genuine 404 before accepting a version allows fallback.
Accepted version and revision floors survive restart, failed document retention
and private-source switches. Existing catalog schemas and signatures are unchanged.

Native ACE base cards additionally declare `MusicEditing` and `[music.native]`.
The profile preserves generation/editing model truth and exact primary, text
encoder/tokenizer and autoencoder artifact closures, independent of runtime
availability. It excludes model-repository Python, requires runtime-owned code,
and leaves existing GGUF serialization unchanged. Public model metadata reports
native variant/edit modes/part classes/geometry. Existing engine placement and
legacy/manual worker startup reject this distinct artifact contract until a
native execution implementation exists; no editing endpoint is implied.
`native_music_artifact_sources()` groups the three roles by exact source. Shared
external encoder/VAE files use one required `music_component` transaction, while
same-primary-source roles join the base selection. Store base completion waits
for every source; installed records, offline checks and preservation retain the
complete selected closure and role loader roots. The fixed receiver-owned capture
notice is the only extra native file allowed during recovery. Primary-only cache
presence does not count as download completeness. This byte lifecycle leaves the
native placement/startup guard in place until runner integration exists.

Native external sources use deterministic `skulk-native/<digest>` data aliases,
binding repository, immutable revision and complete grouped bundle identity.
Store/staging, active-task deduplication, peer validation and preservation use
that key; primary transaction directories bind the entire source group. Equal
data selections can serve multiple owners without rewriting their cards or
sharing execution authority. Original-pinned files may be linked into independent
generations. Legacy repository aliases require exact selections and respect
deletion tombstones. Native metadata reads and cached-completion revalidation run
outside the coordinator loop; missing required sources invalidate success.
Exact bundle paths override legacy layout exclusions; failed/cancelled replacement
retains the previous canonical generation.
Native completed store-cache reuse checks retained hashes and original pins in
a background thread under the publication fence. Shared source records retain
historical-owner provenance without letting that owner's deletion revoke other
models' data custody; explicit source deletion still suppresses reconciliation.
Cache verification waits for the publication fence and hashes outside the short
download-admission lock, then rechecks the selected status before returning.
Unrelated admission and active-transfer cancellation remain available. Cancelled
verification drains its file thread before releasing that fence. Pinned existing
files are checked against their original object identity during download reuse:
online retries replace corrupt bytes; offline reuse refuses them.

The built-in native ACE package/process family lives in `packaging/skulk-ace-step/`.
Native install guardians and resident Demucs/ACE processes enforce inherited
`PYTHONDONTWRITEBYTECODE=1` as well as `-I -B`: dependency console helpers can
re-exec plain Python and must not invalidate the sealed runtime with bytecode.
Keep strict interpreter/import verification; generated caches are not trusted.
Its resident CLI forks a detached custody guardian before Torch/thread startup.
That process retains inherited service/source fences after Core or native-leader
death. An unreaped group anchor protects the original group identity; only actual
member drain permits guardian exit. Core waits for the guardian's private drain
pipe before file recovery; timeout retains ownership and is retryable.
Its mutually exclusive private `--probe` mode executes verified libraries without
weights/configuration and returns `NativeMusicLibraryProbe`, separately from
loaded-model readiness. CUDA precision follows native compute capability
(SM8+ BF16, earlier FP16) rather than Torch BF16 emulation; MPS probes its separate
FP16 autoencoder policy. Both CLI modes require the actual parent/dedicated group.
Its Python 3.12 interpreter and exact four-platform archive catalogs (including
`windows-amd64` CPU and CUDA 13.0 profiles, where the detached Job Object guardian
inherits `<lock>.children` fences and `ResidentMusic` binds the verified base
interpreter child PID spawned by the Windows venv launcher) stay
separate from Core/Studio and all model weights. `build_ace_step.py` seals only
selected pinned source, the explicit inference namespace override, closed owned
adapter modules and runtime-owned model-code identities. Inputs stream with a
second digest check; clean Git inputs and deterministic regular members are
required. `provisioning/demucs_package.py` verifies/bootstrap exactly two built-in
audio layouts; Demucs runtime preparation retains an independent source-family
fence. This is not an engine plugin ABI or ready-backend registration.

The native ACE workflow keeps current-source checks separate from explicit
`build-inventory` reproduction of all six fixed archives. Each exact descriptor
resolves its producer through `ace_step_package_revision`: the five retained
CPU/Metal/CUDA build3 objects use `ACE_STEP_ADAPTER_REVISION`, while ROCm build5
uses the independent `ACE_STEP_ROCM_ADAPTER_REVISION`. The selected adapter Git
revision participates in that package's payload identity; advancing one profile
does not rebuild or replace the other five. Installed
boundary tests use the exact invoking workflow revision, with a separate sparse
validation checkout moved outside the clean pinned producer in `build-inventory`
mode. Candidate `validation-source.json` records both revisions; test-fixture
repairs do not alter package bytes or replace installed native modules. Publication
uses a successful same-workflow/repository/source candidate, verifies all six
fixed sizes/digests with `scripts/verify_ace_step_promotion.py` and hosted
attestations, requires initiative-merged source, and invokes the shared append-only
R2 publisher without rebuilding. Verify public readback and update the private
wheel ledger in the same session. Workflow dispatch registration, package
availability, runtime/device probing and installed model acceptance are distinct.

Native library preparation uses `provisioning/ace_step_runtime.py` and
`ace_step_manager.py`. They retain exact package/payload pins, verify the complete
cached interpreter and import tree before execution, and run the same weights-free
probe under the install guardian's existing session/fence. The resident CLI is
not nested inside that guardian. `demucs_runtime.py::SealedRuntimeCache` and
`native_runtime_manager.py` share publication, cancellation, retained cleanup and
observation lifetime with Demucs, whose CPU/Metal policy stays unchanged.
Candidate availability does not appear in `engine_builds`; only successful actual
preparation does, and loaded-model readiness remains independent.

Trusted storage profiles bound complete packages/installed trees to CPU 1/4 GiB,
CUDA 4/8 GiB and ROCm 3/10 GiB. GPU dependency archive members are capped at
768 MiB and expanded members at 1 GiB. Installed accounting includes both retained
nested archives and expanded imports. Manifests cannot raise these Core-selected
bounds. The ROCm raw Linux target makes no inferred complete GPU-library libc
claim; its independently known Python 2.28 requirement is still enforced.
The producer has separate exact CPU, Linux x86_64/ARM64 CUDA and Linux x86_64 ROCm
inputs. The pure ROCm metapackage records original source/tool/epoch/target pins
and is reproduced twice by `build_rocm_metapackage.py`; runtime installs only its
sealed wheel. Its producer tool is independent of runtime dependencies.
Only the fixed ROCm producer traverses declared dependency extras; each active
extra must have a complete exact wheel closure. CPU/CUDA still refuse extras.
The six native CI jobs cover three CPU targets, two Linux CUDA targets and Linux x86_64
ROCm, with matching variant selection in the producer, stager and verifier.
Hosted GPU-package jobs run CPU boundary checks; real accelerator probing and
model qualification remain separate. Actual ABI/loader/device qualification remains required. These
definitions do not yet register native worker placement or published inventory.

Native pre-write custody separates `workspace/loader` from retained
`workspace/requests`. Core's `worker/runner/ace_step/workspace.py` acquires an
inheritable service fence and journals all three directory inodes before native
admission. The child checks those identities and an empty loader before loading;
it also requires a Core-created, journaled empty result inode before each call.
After actual process-group drain, loader recovery removes only its complete known
fourteen-file data/three-file code closure and bounded private caches. Foreign
entries, replaced inodes, links or failed deletion retain cleanup ownership.
Loader disk reservation includes the selected copies, three 2 MiB code upper
bounds and 256 MiB of dynamic cache; it is not an inference memory estimate.
Request results have independent receipts and survive loader cleanup/restart.
`ace_step/process.py` independently binds private result JSON, PCM24 peak/digest/
geometry, original WAV and aligned float conditioning to the admitted request and
ready model. These components do not themselves activate Worker execution.

The Core `ace_step/resident.py` supervisor owns that prepared workspace and
inherits its service/source fences into one dedicated native session. It checks
exact model/payload/component readiness, bounded 256 KiB correlated control,
contiguous request sequence, serial admission, coalesced progress and separately
bounded terminal/diagnostic storage. Control writes are nonblocking under a hard
deadline. It polls actual process/resource state during calls and idle readiness.
Cancellation/error drains the complete process group and joins pipe readers
before reclaiming the active partial result or loader view. Failed drain/cleanup
retains ownership for explicit retry. Successful output keeps its independent
receipt across model close/restart; native completion is not a delivery ACK.
Worker/bootstrap and memory-policy integration remain separate from this owner.

`music.native.tensor_layouts` optionally carries all three exact safetensors
prefixes' lengths/SHA-256 and complete dtype/tensor/logical-element counts.
Omitted defaults preserve old serialized identities. The bounded
`shared/models/native_music_layout.py` projector checks dense complete extents;
intrinsic serialization is independent of effective loader precision and peak
memory. `native_music_runtime.py` binds all three selected source/root/file
identities, actual prepared library math, payload, two threads and duration
ceiling without tested-hardware allowlists. Its floating tensor-state projection
is not a RAM-fit threshold; unknown buffer/packed semantics remain unknown.

`ace_step/artifacts.py` independently hashes all fourteen complete selected
objects through bounded no-follow reads, checks Git blob framing, ordinary-file
stat stability and actual tensor prefixes, with cancellation checkpoints. Store
hard links remain valid. Native loader copies are independently verified again.
`ace_step/model.py::NativeMusicModel` binds the complete rank-zero placement,
shard `native_music_policy`, exact prepared build/probe, actual selected bytes
and loaded component receipt. A model actor includes inspection/result ownership
as well as inference; concurrent close stops and drains it before returning.
Optional unknown header geometry may be refined from verified files without
changing admission; declared geometry still must match. A short readiness
handover joins idle polls before native submission; polls during inference use
the last observation instead of competing for the resident request actor.
Closed generation/edit tasks preserve resolved seed/text/source/frame coordinates.
Results remain in independent delivery custody and failed unsubmitted cleanup
retains retry ownership. Failed pre-write preparation rolls back only its new
empty result/receipt;
failed rollback fences the model and retains parent/child identity for retry,
preserving replacement directories and new content. The empty-result fallback
survives early resident refusal and is cleared only after successful resident
completion; close drains the resident before reclaiming it. Worker preparation,
bootstrap/media activation and shared peak-memory admission are still required;
keep native placement guards until
those are connected and accepted.

`ace_step/runner.py::Runner` adapts that binding to the shared bounded runner
dispatcher. Generation and editing share one active slot and at most four
admitted waiters. Actual load/warmup and current resident liveness gate readiness;
cancellation or failure drains the retired model before a bootstrap-supplied
factory creates a fresh unloaded lifetime for the same placement. A failed
replacement withdraws readiness after the admitted task's terminal event.
Complete results are checked against task, operation, seed and model/payload
identity, then emitted as path-free music metadata. Closing a model preserves
journal-owned completed WAVs. Worker placement does not yet supply this runner adapter with its prepared
private context; no package, model or hardware support claim is granted.

Native editing and separation retain the public ErrorChunk reason in the
supervisor until final failure, then forward one existing TaskFailed with a
1,024-character diagnostic. This preserves the cause when ordered control wins
the race against DATA, without changing cancellation, timeout or other tasks.

Native editing job contracts live in `shared/types/music_edits.py`: closed
task-discriminated inputs, source-clock integer floor/ceil conversion to 48 kHz,
card-bound edit modes/classes/lyrics/duration and a seed resolved exactly once
before dispatch. `MusicEditing` command/task metadata contains no PCM or paths.
Master native generation/editing admission shares pending reservations across
commands and requires a complete idle loaded instance with current exact live
backend/build resources. `api/music_edit_jobs.py` and separation share exclusive,
uncertain-write-fenced index I/O in `api/media_job_storage.py`. Edit completion
requires native metadata, render finish, independently verified synced WAV and
drained return ACK. `api/music_edit_media.py` checks all encoded PCM24/stereo/
48 kHz facts/peak and retains failed-cleanup capacity. Source custody reuses
read-only audio-task protocols and actual strict task instances; result cleanup
is injected for the engine's exact owned layout. A bounded index-independent
cleanup actor retains source/result ownership and admission after terminal
metadata until both stores drain, including after a storage-fenced sweeper
retires. Original-only cleanup preserves completed WAVs; incomplete DELETE
returns 503 without forgetting metadata, and unresolved orphan purge blocks edit
storage readiness. `MusicEditAPI` registers six
`/v1/music/edits` routes before legacy dynamic music IDs, under existing auth
and operator inference scope. Multipart OpenAPI embeds the closed task schemas.
`NATIVE_MUSIC_RENDER_SECONDS` shares a finite two-hour ceiling between the placed
edit API owner, native cooperative configuration and runner hard deadline. The
separate 45-second placement and five-minute post-render return limits remain.
Shared upload/source-sender helpers and `AudioInputReceiver` keep original
verification and cancellation joined. `MusicEditingChunk` carries path-free DATA
provenance; `music_edit_source` and `music_edit` are addressed input/output media
roles. API queues, cancellation, failure and session reset include edits. Reverse
controls send outside the actor lock, retain admission until drained and filter
same-node ACK echoes. Native Worker execution joins explicit preparation and
complete admission. Studio edit creation and installed acceptance remain
separate integration/product gates.
Edit and separation render metadata close only their metadata receivers. Their
accepted task remains live until verified WAV custody and drained return ACKs
agree (all four stems for separation). Cancellation submission precedes
TaskFinished stream finalization for both paths. A
durable-index uncertainty fence aborts accepted native work, retires only this
service's sweeper and returns actionable HTTP 503 without crashing host tasks.

`shared/types/native_music.py` is the canonical dependency-light private protocol.
The resident verifies complete data/code before native import, explicitly probes
the requested lane, observes all component dtypes/devices, and verifies the actual
native source tensor against canonical FLOAT WAV samples. Context headroom gain
is explicit; originals are unchanged. One active request and contiguous control
sequences guard the loaded model. Private 0600 PCM24/result files are synced
before completion. Native errors permanently retire the handle; the CLI kills
its dedicated group even if terminal output fails, and its parent guardian kills
an orphan. Never clean partial native state until that group has drained.
Conditioning appends a recorded zero tail to the pinned 1,920-sample codec grid,
preserving original samples and edit ranges. `conditioning_padding_frames`
excludes Continue's intentional extension. Only that exact aligned extent or the
128-latent decoder minimum may be removed after full finite-sample validation;
`padding_frames_removed` retains the removal. Arbitrary length repair and
generation cropping remain forbidden.

After initialization and before Ready, the adapter installs a typed per-handler
source encoder bounded to 15s / 720,000 samples with the pinned 2s overlap-discard
default. Shorter explicit windows and complete context/latent clocks survive.
This replaces upstream's capacity-derived 30s window for that instance only;
codec computation and other handlers stay unchanged. The same handler's decoder
is capped at 256 latent frames / 10.24s while retaining shorter automatic and
explicit windows. Query native automatic sizing on every decode, including its
128-frame low-memory/failed-query fallback; retain
native overlap/discard, offload choice, CPU fallback and stricter MPS clamping.
The full output clock and live allocation guard stay unchanged. Global free GPU
memory does not enlarge this instance's workspace; qualify memory and fidelity
against the exact new native payload before making that claim.

The revised ACE producer emits wheel build tag `2` with matching WHEEL metadata,
retaining original untagged and build1 objects for rollback. The Core reader
accepts only these three forms; fixed inventory still owns exact hashes. CI consumes
descriptor filenames and triggers on inventory updates. A new digest must never
reuse a published filename with different bytes.

Build-time `producer_tests/` and `pyrightconfig.build.json` run with Core Python
3.13. Native checks use `runtime_checks/check_*.py`, installed-only
`verify_runtime.py`, and the separate Python 3.12 typing project. The ACE boundary
workflow builds twice and executes fresh offline packages on macOS ARM64, Linux
x86_64 and Linux ARM64. These checks do not load music weights or qualify a model.
Package evidence alone must not remove native placement/startup guards,
advertise capacity or establish public editing availability. Model-byte custody
has its separate complete download/store/preservation contract above.

`ace_step/context.py::NativeMusicRunnerContext` retains prepared runtime, private
roots, source-reader custody and a required live resource guard for local spawn.
Its unloaded wrapper resolves complete installed sources only at LoadModel,
after normal downloads, with exact primary-card identity and a shared finite
load budget.
Worker LoadModel preflight uses the same exact recorded primary resolver
off-loop, including verified installed generations without generic aliases;
missing or stale primary records refuse dispatch before deferred full-source load.
Native processes and their guardian inherit the existing reader
lock. Close permanently retires a wrapper; a failed drain retains the model for
retry, and normal runner recovery needs a fresh wrapper. Bootstrap requires the
explicit context for native music. Its supervisor retains the reader through
process exit, carries MusicEditing through normal lifecycle bookkeeping and
routes complete metadata via DATA plus a dedicated media callback. Native
creation requires both generation and edit delivery callbacks. Worker
preparation and native resource publication remain unconnected.

`worker/native_runtime_preparation.py` shares the bounded asynchronous
preparation lifetime between the built-in Demucs and ACE facades: executor
queue time consumes the original deadline, cancellation joins native work,
and failed close remains owned for retry. ACE's path-free `library_probes()`
snapshot contains only current verified device/precision observations.
`NodeResources.native_music_probes` is additive and requires each receipt to
match an advertised ready backend and exact engine payload. Empty observations
are omitted for older strict telemetry readers. Worker publication, model
readiness and shared peak-memory admission remain unconnected; the native
placement guard still applies.

`shared/models/native_music_memory.py` is the version-one shared phase policy.
It projects all three components at actual precision, FP32 encoder/VAE loading
copies, libraries, bounded media and the pinned decoder's temporary CPU VAE
fallback. The forward allowance is an explicit unqualified estimate: 2 GiB
minimum, scaling to 8 GiB at the 120-second mounted ceiling. Exact headers
replace visible conservative unknown-layout bounds; neither grants support.
Separate host/device peaks and simultaneous unified physical peaks feed the
same pure fit/reservation functions. Every commitment retains its unallocated
peak, including loaded idle models' future workspace. Only verified exclusive
allocations in the exact capacity snapshot reduce that charge; unknown or stale
allocation facts credit zero. Shared credits measure unique physical storage.
All commitments also bound the total ceiling. Native model load recomputes
the projection from verified files and refuses an increase in any phase before
creating its workspace. Policies bind `memory_policy_version = 1`.

The canonical `NativeMusicMemoryCapacity` contract records a collection time,
host capacity and the native runtime's actual device zero. Native package
`memory_probe` samples CUDA/HIP free/total and driver topology on that device;
MPS records its working-set ceiling and the single host physical pool. It never
adds other GPUs. Cache preparation refuses a missing/unsampled receipt. Shared
admission refuses observations older than two minutes or over thirty seconds
ahead of the caller clock. Worker sampling/publication and placement consumers
must still be connected before native capacity can be advertised.

Native package `live_resource_guard` is also required. The prepared model binds
its exact `NativeMusicMemoryBudget` phase ceilings into the isolated process.
`resources.py` samples its actual leader RSS, CUDA Torch reserved/MPS driver
allocation, ROCm process-owned DRM buffer totals, and raw host/device/shared
availability before load and every half-second across
loading, inference and idle residency. Initial fit and all admission owners use
the same pure budget fit and pressure-headroom normalization: reserve up to
512 MiB of host/shared and 256 MiB of device capacity, each capped at 5% for
small pools. Normalize once before charging held/pending reservations.

`rocm_memory.py` resolves actual HIP device zero through Torch's already loaded
dependency, matches its PCI address to this process's DRM clients, and counts
all requested memory regions, including driver workspaces/nonresident storage.
Alias descriptors use conservative regional maxima per client. Missing or
ambiguous identity/accounting fails closed. This avoids the inference allocator
statistics mutex; allocation ceilings and freshness deadlines remain unchanged.

Live checks enforce allocation ceilings and pressure floors, not a second full
workspace reservation on every poll. RSS earns no exclusive-allocation credit;
on unified memory its ceiling is the simultaneous phase peak, and RSS plus GPU
allocation is never presented as measured unique physical usage. Peak/soak
qualification remains required. The native observer retires its private group
on sensing or egress failure, even with closed diagnostics. Core retains one
latest private memory frame, verifies leader/payload/device/sequence, refuses
readiness before the first sample and checks five-second freshness after a
blocking terminal dequeue. Initial sensing has a 30-second startup budget;
native control writes are serialized and have a two-second drain deadline.
The independent guardian still owns file locks through actual group drain.
Inventory requires the memory-probe and live-resource-guard features; candidates
from before those features cannot activate. Current Worker package preparation
and native placement consume those same contracts.

Worker `NativeMusicMediaOwner` connects authoritative native task creation,
snapshot recovery, addressed source/result ingress and shutdown. The planner
waits for a durable generation writer intent or verified edit original. Four
serialized source/result journal slots include generations without input WAVs;
recovery fails uncertain local work and waits for inherited reader drain.
`NativeMusicOutputProducer` verifies native PCM24/48 kHz stereo output, streams
`music`/`music_edit` and retains files through exact terminal ACK and sender join.
Failed cleanup keeps its slot. Audio.cpp/speech/separation contracts are separate.
Terminal DATA can retire execution before WAV delivery finishes. Task removal
alone cannot cancel a registered result; explicit failure/cancellation and
correlated reverse control still abort the independent bounded sender.
`NativeMusicHostGuard` is an immutable picklable local process callback using
fresh actual child/host/RSS checks without capturing Worker State or Torch.
Private native sensing still owns actual device allocation and heartbeat facts.
Core and native share portable Mach wired/anonymous/compressor accounting with
a bounded one-second vm_stat snapshot and psutil fallback on macOS. Native
platform filtering selects only the explicit ACE device lanes with the required
artifact profile; current fixed package/probe and full phase fit remain required.

`PrepareAceStep` selects one fixed complete-package digest and explicit native
device. The master orders `AceStepPreparationRequested` with a thirty-minute
absolute budget; the Worker runs its existing cache/controller off-loop.
`AceStepPreparationCompleted` binds that request/package/device, carries fresh
verified resources only on success, and otherwise supplies a bounded diagnostic.
The master checks those facts against its fixed inventory before updating the
live resource view. Worker periodic gathering derives build IDs and native
probes from one locked observation snapshot; installable packages never enter
ready backends. The Worker drains this controller during shutdown.
`api/ace_step_preparation.py::AceStepMountPreparer` connects ordinary/exact
public mounts to this barrier: four pending requests maximum, one absolute
thirty-minute budget across all candidates and command queues, exact
request/owner/node/package/device completion correlation, then shared actual
phase/memory admission before forwarding request-scoped prepared resources.
The Master refuses expired/unknown-profile requests and cannot renew their
original budget. Genuine OS/CPU and generic device requirements select
candidates; empirical qualification is never a permission gate. Native profile
compatibility infers `ace_step` without mutating immutable card bytes; its four
device lanes exclude Vulkan and cannot load GGUF or text artifacts. Installed
acceptance remains separate from these source connections.

`shared/models/native_music_admission.py` provides the pure common assessment:
current fixed-profile library proof, actual timestamped device-zero capacity,
one pressure floor and complete deduplicated pending/committed costs. Native
idle workspace remains held; a CPU-only target includes a shared GPU's physical
peak. Other engines use their existing concrete-shard footprint contract.
Unknown topology earns no host-memory saving, and unknown RPC partitions refuse
native admission. Only the exact unchanged Worker creation owner may exclude
itself. Raw capacity is retained separately from reserved capacity for the live
guard's physical identity. Ordinary and exact Master placement now use this
assessment against raw native observations and the complete pending/Steward/
indexed instance map, independent of already-reserved generic pool inputs.
Exact callers cannot supply a cheaper policy or partial native shard. Ordinary
placements beside native work retain its full phase costs, including discrete
GPU host staging and shared physical peaks; missing restored policy closes the
affected pools, and GPU coexistence cannot borrow another device's capacity.

Worker native creation runs before the generic text fit guard and remains
tracked while package verification runs off-loop. It refreshes the actual
library/memory probe, acquires the native media reader fence, then rechecks
authoritative placement, repository trust, exact runtime, math and complete
memory commitments under the staging transition lock. The supervisor receives
a real lazy NativeMusicRunnerContext and immutable NativeMusicHostGuard; no
model source is required until normal DownloadModel/LoadModel. Failed/cancelled
transfer closes the fence, and removal/snapshot replacement cancels an owned
preparation request. Validated resident memory frames use bounded local
diagnostic IPC to retain one current supervisor observation without changing
phase/history. Worker resource gathering refreshes only the same exact library
and physical pools from a live current owner; stale/dead/foreign/withdrawn
observations grant no capacity or allocation credit. Cold/expired repairs
return actionable preparation-pending diagnostics. Signed distribution and
installed platform/music acceptance remain separate gates.

Cold Worker startup now owns a bounded cached-only native engine recheck, before
ordinary restart placement can consume freshly verified library resources.
`NativeRuntimeManager.cached_lanes` reads exact eligible fixed-inventory archive
paths only; no hint or completion receipt is readiness. The existing controller
revalidates original bytes and actual device offline, even on online nodes, with
one 120-second attempt per engine. No cached archive means no engine install or
download. Failures remain diagnostic/unready and do not stop the node. Shared
CPU/Metal archives probe CPU last so a failed accelerator cannot withdraw the
final CPU fallback. Resource publication follows verification; placement, actual
model readiness and memory admission stay independent. Shutdown joins discovery
and native work before cache close. Cover cold-cache restoration, corrupt/offline
refusal, empty installations, shared-lane failures and cancellation/drain in tests.

The pinned ACE service writes `.cache/acestep/progress_estimates.json` inside its
private loader. Recovery permits only that exact timing file, at most1MiB and
counted within the existing256MiB combined cache budget. Unknown sibling data
still refuses cleanup before any deletion; live kernel fences, directory inode
checks and separate retained audio/result receipts remain required.

## Exact fixed-inventory publication

`demucs-native-boundary.yml` keeps its ordinary `verify-current` path and adds
explicit `build-inventory` and `publish-inventory` dispatches. The inventory job
reads the selected Core source; only an explicit inventory build checks out
`DEMUCS_ADAPTER_REVISION` to reproduce all three original CPU archive identities.
The producer revision is part of the payload, so a newer current-source archive
cannot replace a fixed pin even when its adapter modules are unchanged. Separate
producer/controller checkouts let current Core supervise and qualify the exact
old-producer package, rather than accidentally testing an obsolete controller.

Each fixed candidate must match every descriptor field and pass the existing
fresh offline install, codec/math, verified cache reuse, pinned model load/export,
resident cancellation/reload and owner-death checks. The weights remain a
separate immutable download. Hosted provenance is emitted only for explicit
inventory candidates; package availability does not advertise a ready model.

After review and initiative merge, publish from the SAME reviewed source as the
successful inventory run. The publisher refuses another workflow/repository/head,
incomplete or substituted archives and non-hosted or wrong-source attestations.
`scripts/verify_demucs_promotion.py` uses the shared bounded exact-byte selector
with the complete three-object Demucs inventory; neither CLI nor dispatch accepts
caller-selected hashes or platform subsets. The existing ACE CLI retains its
six-object default. Publication uses the globally serialized append-only engine
index writer and does not rebuild candidates. Complete public SHA/size and PEP503
readback plus a same-session private engine-wheel ledger entry are still required.
CPU and Mac Metal packages do not imply Linux CUDA/ROCm separator packages or
qualified model/hardware/music behavior. Actual device probes, trust and live
resources remain independent requirements.

## Explicit node-download retry

The operator-authorized `POST /download/start` dispatches `RetryDownload` on
`DOWNLOAD_COMMANDS` after validating exact catalog truth. This distinct typed
variant preserves the existing `StartDownload` wire shape and automatic planner
semantics. `DownloadCoordinator` consumes only a same-artifact terminal failure
for an explicit retry, clears that attempt's progress throttle and starts a new
attempt identity through the normal verifier/capacity path. A retry
arriving during failure publication suppresses old callbacks and waits on the
existing cleanup-to-queued-start handoff; it does not overlap owners or delete
files. One admission lock orders the entire handoff preflight and registration
with targeted start, cancel and delete commands, so a second request cannot
create a competing owner. Unscoped cancellation also withdraws a queued retry;
an old attempt-scoped cancellation cannot withdraw that new intent.
Active/completed starts remain idempotent. Deploy compatible target
readers before using the new command.

A worker also sends `RetryDownload`, for the first download request of each
placement (`download_start_command` in `worker/main.py`, tracked per instance
in `_download_requested_instances`); every later request of that placement is
a plain `StartDownload`. The master's recovery resets its own failed record to
`DownloadPending` after tearing a placement down, and the node's coordinator
keeps the failure in memory: without the retry, every later launch of the
model on that node replayed the old failure at once until the node restarted
(seen with a full disk that had since been freed). Keep the retry to the first
request: the planner can ask again before a fresh failure reaches cluster
state, and those repeats must stay plain starts so they cannot loop. An
automatic placement loop is paced by its own owner (the steward invariant
tries once a minute).

### Protected installed native read host

The serving API registers `/v1/native-capabilities` through
`api/native_calls.py`. Only actual direct owner authentication can mint a root.
`extensions/native_calls.py` verifies live declarations against signed installed
contracts and recomputes delegated contexts through the public compiled native
kernel. Core supplies generic host authority; application/provider behavior stays
in installed capabilities. The initial enrollment policy is disabled and permits
only exact trusted local unary reads.

Signed discovery shares the installer's512KiB envelope bound. At most64 owner
probes run concurrently across the host under a3second directory observation
deadline, followed by bounded RPC cleanup. Connections coalesce per installation;
unresponsive owners do not serialize unrelated handshakes. Partial results retain
installed-path order and never replace current dispatch policy/runtime checks.
Per-owner probe admission runs before shared-slot acquisition: duplicate waiters
cannot consume another owner's probe capacity. RPC probes remain caller-owned.
Threaded metadata verification retains separate ownership after observer timeout,
with one in-flight task per installation and64 across the host. Only identical
bindings/metadata join; installer fences remain held until the worker completes.
Completed results are not cached. Normal or cancelled shutdown drains workers.
Owner startup waits up to30seconds for installer ownership before verification
or execution, so brief discovery contention does not consume crash backoff.
Selection and stop intent are rechecked before launch; calls are never replayed.

Normal `RuntimeService` startup provisions a Core role key at the manager profile
and a runtime/transport/lifetime-bound owner sidecar. The mirrored private
`native_host_protocol.py` / `native_host_rpc.py` authenticate roles and sequence
frames; contexts alone confer no authority. Compatible owners bind execution to
an actual protected child channel/incarnation. A shared `native-policy.lock`
spans the final synchronous policy check and native write, then releases before
drain. Raw body leases last through delivery/cleanup; payloads never enter State
or events. Cancellation and unknown outcomes never authorize automatic replay.
Controlled retirement preserves the genuine failure budget. Same-account code is
trusted, not OS-sandboxed. This gate does not qualify remote Fabric, individual
clients, native streaming, governed effects or inference routing.

Inference caller authority uses the stable `core-profile:<profile_id>` issuer
namespace. The current transport and owner-process lifetime are authenticated
separately. Normal journaled Core reattachment preserves enrolled bearers,
credential lifetimes, revocations and exact grants; stale transport attachments
still refuse. Authority records share an explicit 128 KiB protected-storage
bound, independent of author wire-frame limits.

Native inference sockets keep a sole receiver active during discovery, startup and blocked input writes. Eight queued frames plus the current write use shared payload leases; saturation/disconnect withdraws the exact root and a synchronous trusted caller guard protects dispatch and descendant writes.

Native management UI proxies use separate owner-local loopback origins, with
compiled health/signed surface binding, actual listener custody, browser Origin
checks and incarnation cleanup. Core's managed summary exposes a ready facade
as the existing topology opening link after screening its URL; it never serves
capability scripts under the dashboard origin or grants inference by opening
them. Private child ports and credentials stay out of topology. This is local
browser management, not remote operator delegation or OS sandboxing.


### Native unified chat adapter (experimental)

`api/native_chat_catalog.py` reads only this authenticated caller's metadata,
chat and optional continuation grants. Explicit application-envelope annotations
pair same-plugin/runtime/child/incarnation declarations without deriving an
application proof revision from a native digest. `api/native_chat.py` composes
those entries into the no-store model endpoints and prepares exact Chat/API
requests. `api/native_chat_stream.py` owns HTTP writes inside the revocable
native invocation, retaining output leases through delivery and requiring
native end/control/descendant completion. Valid semantic refusals also drain
terminal/end/control completion before their safe error is delivered. Trusted final delivery runs after
retirement drains, with original-caller/disconnect custody still active and
completed execution unable to delegate. A failed already-started collected
response aborts its transport instead of acknowledging a successful JSON body. Receipt recovery selects transport
with `native_model`; its independent application proof target is unchanged.
The dashboard authenticates catalog reads, withdraws choices on operator
identity changes and keeps receipt recovery on the saved conversation's native
address. Provider account/session/catalog behavior remains capability-owned.
This is explicit destination dispatch; it implements no task routing policy.


## Native music preparation handoff

Worker ACE cached recovery, explicit preparation and runner creation share one
four-owner bounded preparation scope through verification and ownership transfer
to the supervisor. Preserve queue-inclusive deadlines, cancellation/expiry slot
release and the final runtime, reader, placement, trust and memory fences.
Authoritative withdrawal/snapshot replacement must cancel queued creation owners;
active native work still drains before ownership is released. Snapshots preserving
the placement must preserve its owner.
Never return to separate prepare/commit windows that let another preparation
withdraw the verified library before the runner takes ownership.
Master restart recovery credits late indexed/pending operator mounts once per
instance while awaiting library information. Its private accounted set must also
include placements it already restored: never consume multiple recorded copies
with the same instance. Dying placements do not count; the next head intent keeps
its own information deadline. No inference replay or new wire/State type follows.


### Signed runtime version pairs

Runtime envelope versions are interpreted with their signed release version.
The application-root pair `(3, 1)` keeps legacy manifests, plain canonical
signature bytes and its original digest. Native pairs `(3, 2)`, `(4, 2)` and
`(5, 3)` retain their domain-separated signatures and exact profile cohorts.
The host chooses one signing scheme from the declared pair before verifying;
it never retries a failed signature under another scheme. Strict record readers
refuse mixed application-root/native claims. Selection, retained-state identity,
management summaries and installation use the same distinction.

The coordinated host uses networking bindings `0.2.10`, combining the one-minute
mDNS discovery query, subscription-reannouncement repair and bounded telemetry
diagnostics. Keep its package version distinct from either earlier branch so
normal `uv sync` rebuilds the combined source instead of retaining a cached wheel.
These repairs preserve network protocol `v0.0.3`; their wire-neutral entries and
original branch versions remain in `rust/networking/WIRE_COMPAT.md`.

Invocation-scoped native discovery uses the protected `describe_inference` RPC
with an explicit `query_kind="directory"`. Core looks up the actual peer/parent,
validates scope/input correlation, intersects fresh listings with the original
caller's narrowed targets/domains and current grants, and excludes ancestry/self
identity across versions. One independent monotonic query slot remains owned
through guarded physical delivery; cancellation, completion and revocation
withdraw it. Metadata is bounded to4096 offers/8MiB. The mirrored RPC reserves32
metadata slots independently of32 ordinary roots and96 media operations. This
read-only metadata seam grants no permissions and implements no routing.

The native7 discovery candidate omits observed runtime generations outside the
original caller's current exact grants before constructing a scoped directory.
Other permitted destinations remain visible; guarded delivery still repeats
caller, policy, parent and owner checks. An empty eligible directory is valid.
