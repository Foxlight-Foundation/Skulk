---
id: placement-and-memory
title: Placement and memory
---

<!-- Copyright 2025 Foxlight Foundation -->

Placement is how the master decides where a model runs: which computers, which
engine on each, how the model is split between them, and how large a context
window it gets. Memory admission is the part of that decision that asks "will
it fit?", and it is shared with the worker, which asks the same question again
just before it loads anything. Getting this right matters because a model that
is admitted but does not fit is not a clean error: the engine runs out of
memory mid-load, and on Apple Silicon an aborted Metal process can leave GPU
memory wired until the machine reboots.

Two rules shape everything on this page:

- **Compatible untested hardware stays eligible.** A machine may run a model
  when its engines can technically serve it and it has the memory. Whether
  Foxlight has tested that exact machine is evidence, never a permission list.
  The full contract is in [Model and engine compatibility](../engine-compatibility.md).
- **Memory fit is configuration-specific.** "Does it fit" is answered for the
  actual engine, its cache settings, the context window and the concurrency,
  not for the model in the abstract. The planner, the reservations, the context
  sizing and the worker's guard all use the same estimator with the same
  stamped settings, so they cannot disagree.

## How it works

A placement starts as a `PlaceInstance` command (from the dashboard,
`POST /place_instance`, the steward, or a repair). The master handles it in its
command loop, one command at a time, with `place_instance` in
`master/placement.py`, which runs the whole flow below. The result is a new
instance, announced as an `InstanceCreated` event; the workers on the chosen
nodes then download and load it.

An **exact** placement is different. A `CreateInstance` command
(`POST /instance`) carries an instance the caller built, and the master adds it
with `add_instance_to_placements` rather than planning it: it checks the card
and the memory fit, but it does not recheck current topology or whether each
node still supports the chosen engine and build. A client that creates exact
instances must take a fresh preview for its target, check live node support
before submitting, and keep checking support and readiness afterwards, as the
[API guide](../api-guide.md) says.

```mermaid
flowchart TB
  Cmd["PlaceInstance"] --> Cand["Candidate cycles<br/><sub>topology, min_nodes,<br/>single-host workloads</sub>"]
  Cand --> Filter["Hard filters<br/><sub>exclusions, isolated data plane,<br/>participation, engine compatibility,<br/>one common multi-node engine</sub>"]
  Filter --> Fit["Memory admission per cycle<br/><sub>per node, with reservations</sub>"]
  Fit --> Rank["Pick one cycle<br/><sub>fewest nodes, then engine order,<br/>locality, free memory</sub>"]
  Rank --> Split["Split the model<br/><sub>pipeline, tensor, RPC,<br/>or one whole shard</sub>"]
  Split --> Stamp["Stamp the decision<br/><sub>backend, build, settings,<br/>context window, exclusions</sub>"]
  Stamp --> Ev["InstanceCreated"]
  Ev --> Guard["Worker load guard<br/><sub>same estimate, live memory</sub>"]
  Guard -- "does not fit" --> Refuse["RefuseInstancePlacement<br/><sub>master re-places</sub>"]
```

### What the master looks at

Placement reads, and never changes, these inputs:

- **Topology.** The graph of which nodes can reach which. Placement works in
  **cycles**: a set of nodes connected in a ring, which is the shape a
  multi-node engine needs. Every single node also counts as a cycle of one
  (`Topology.get_cycles` in `shared/topology.py`).
- **Node resources** (`NodeResources`, from telemetry). Each node advertises
  the **backends** it can serve as `<engine>-<compute>` tags, such as
  `mlx-metal`, `llama_server-vulkan` or `vllm-cuda`, plus its exact engine
  builds, hardware classes, participation role, engine memory settings,
  llama-server slot settings and engines it could install on demand. How a node
  works these out is on the [node facts](./node-facts.md) page.
- **Memory and accelerator readings** from telemetry: free and total system
  RAM, and for GPUs the VRAM total and use, unified-memory verdict and
  addressable host memory. A node reports one GPU. A Linux PC with AMD
  integrated graphics and an NVIDIA card reports the card; with two discrete
  cards of different vendors it reports the one with more dedicated memory.
  The worker's own memory guards make the same choice, so the two cannot
  disagree.
- **Download progress**, so a node that already holds the model's files wins a
  tie.
- **Existing instances and reservations** (below), so memory already promised
  to another placement is not promised twice.
- **Engine orders** and the fleet's **served context default**
  (`inference.served_context_tokens` in `skulk.yaml`, read at placement time).

### 1. Candidate machines

The planner starts from every cycle with at least `min_nodes` nodes, then
removes cycles one rule at a time. Each rule that empties the list raises an
error naming that rule, so a refusal says why.

- **Single-host workloads.** Music, native image and source separation models
  only take cycles of one node. Embedding cards are also single-node, because
  neither embedding runner can shard.
- **Exclusions.** A caller may exclude nodes for this placement
  (`excluded_nodes`). Machines can also be excluded by their stable install ID
  (`excluded_install_ids`), which keeps working when a machine restarts under a
  new node ID. Any cycle touching an excluded node is dropped. Existing
  instances on an excluded node are left alone; exclusion only affects new
  placements.
- **An isolated data plane.** If telemetry positively reports a Zenoh node
  with zero authenticated peers while other live nodes use Zenoh, every cycle
  touching it is dropped: a model there would load fine but its output could
  never reach anyone. An unknown peer count (during startup) does not exclude a
  node. See [networking](./networking.md).
- **Participation and engine compatibility.** A node is ineligible when it is
  not a full participant (a management or edge node), or when none of its
  advertised backends can serve the model (next section).
- **One common engine across the cycle.** A multi-node placement runs one
  engine on every node, so a multi-node cycle is kept only when some single
  engine is advertised by every node and can shard across nodes
  (`engine_supports_multi_node` in `shared/backends.py`: MLX through its ring
  or RDMA, and `llama_server` through llama.cpp's RPC pooling). An MLX-only Mac
  and a llama.cpp-only Linux box therefore never form one placement.
- **Tensor sharding** drops RPC cycles, because RPC splits layers only.
- **Vision over RPC** needs every node to share one exact
  `llama_server-cuda`, `-rocm` or `-vulkan` tag.
- **Required nodes.** A caller (or media preparation) may require that certain
  nodes are in the cycle.

When the topology or telemetry is simply incomplete (nodes known but not yet
connected, resources or memory not yet reported), the planner raises
`PlacementInfoPendingError` instead of a hard error, so callers retry rather
than report a false failure.

### 2. Which engine

**Compatibility is a hard filter; preference only ranks.** For each node,
`_card_platform_backends` in `master/placement.py` works out which backends
could serve this model there:

1. Start from the card's declared engines (`placement.compatible_backends`),
   expanded so a bare engine name accepts any compute lane the node really has
   (`expand_engine_backends`).
2. Add engines the signed registry's engine-support list maps to this model's
   architecture, artifact format and quantization
   (`registry_compatible_backends_for_node`). A card with no declared engines
   places only through these mappings, and waits for telemetry to resolve them.
3. Subtract **platform truth**: things Skulk's runners cannot do yet, kept in
   code rather than on the card (`platform_compatible_backends` in
   `shared/backends.py`). Examples: vision only on engines that can load the
   projector; speech only on `mlx_audio`; tool-calling cards off vLLM unless
   the card pins a vLLM tool parser; embedding-only lanes kept away from chat.
4. Subtract engines whose known build cannot serve this node or model
   (`runtime_backends_for_builds`), such as a native image build compiled for
   other GPU targets. Qualification history never removes a backend here.
5. Drop an engine whose cache settings on this node are invalid, and keep
   add-on engine packages off any card other than text generation.

The card stays a statement of what the model is. When a runner gains a
capability, the code gate is lifted and no card needs editing.

**Engine order.** When several engines qualify, one order ranks them
(`_engine_order`, built with `layered_engine_order` in
`shared/types/engine_orders.py`). It is read from the front:

1. an order given for this launch (`engine_order` on `PlaceInstance`),
2. the person's saved order for the model (`State.model_engine_orders`, set
   with `SetModelEngineOrder`),
3. the card's own default (`placement.backend_preference`).

An entry a node does not have is skipped, so an order can never make a model
impossible to place. Where no entry applies, `resolve_node_backend` falls back
to a fixed rule: built-in engines before add-on engine packages, and a GPU lane
before a CPU lane. Installing an engine package therefore never draws a model
away from a built-in engine nobody asked to replace. Every reader of the order
(eligibility, memory admission, ranking, the backend stamped on a shard) goes
through the same function.

**Add-on engines.** A model the steward runs (`system_role`) is never placed
on an engine package, because the steward needs tools and the package chat
dialect has none. An engine package build that has told a node it does not
support a model is taken off offer for that model on every node
(`engine_builds_unsupporting`, `without_engine_builds`), so the order picks the
next engine. Package details are on the [add-on engines](./add-on-engines.md)
page.

### 3. Memory pools

Memory is checked per node, never summed across a cycle: a 16 GB and a 24 GB
node do not make a 40 GB machine. Which figure a node is checked against
depends on where its engine actually allocates:

| Node | Usable figure | Code |
|---|---|---|
| Apple unified memory, or any shard that lives in system RAM (a `-cpu` lane, MLX) | `min(free RAM, 75% of total RAM)`, the Metal GPU working-set ceiling | `_node_usable_memory`, `gpu_working_set_ceiling` |
| Discrete NVIDIA, AMD or Intel GPU with a GPU-offload backend | `min(VRAM total minus used, 90% of VRAM total)` | `usable_vram_by_node` |
| AMD unified-memory APU (Strix Halo class) | the VRAM figure above, plus free host RAM minus 16 GB of OS headroom, capped at what the GPU can address | `amd_unified_memory_limit` |
| NVIDIA GB10 | `min(GPU free, free RAM minus 16 GB, total RAM minus 16 GB)`, one shared pool; committed placements are capped at total RAM minus 16 GB too | `gb10_unified_memory_pool`, `gb10_working_set_ceiling` |

A GPU node appears in the VRAM map only if it advertises a backend that really
offloads to the GPU. A node with a GPU that advertises only a CPU lane is
checked against system RAM, because that is what it will use.
`backend_offloads_to_vram` in `shared/models/memory_estimate.py` is the one
place that decides which pool a resolved backend draws from; Metal lanes always
use system RAM. The same classifiers run on the worker, so both sides agree on
what kind of machine a node is.

### 4. What a shard costs

`estimate_shard_footprint` in `shared/models/memory_estimate.py` is the single
estimator. For a shard holding a fraction of the model it adds:

- **Weights** at their file size, times an engine overhead factor (1.30 for
  MLX and other Python runtimes, 1.10 for the C++ llama.cpp, audio.cpp and
  stable-diffusion.cpp runtimes), plus a 256 MB floor. vLLM reserves at least
  3 GB of runtime on top of weights, plus a native multi-token-prediction
  workspace when the card enables it. An engine package's signed manifest
  states its own overhead, which replaces the multiplier.
- **Weights read lazily from disk** are left out. A card may name bytes the
  served llama.cpp engine fetches on demand (`runtime.served_lazy_weight_bytes`,
  the Qwen 4 n-gram table); this saving counts only for a shard resolved to a
  `llama_server` lane, which is the only engine launched with `--lazy-mode on`.
- **The attention (KV) cache** for the context being admitted:
  per-token bytes times tokens. Per-token bytes come from the card's KV heads
  and head size at two bytes per element, or from the artifact's own cache
  geometry (below). MLX caches compressed by a configured cache backend use
  their real packed size, but only for known standard layouts; anything else
  keeps a conservative full-precision budget. A card with no KV metadata has
  an unknown cache cost, absorbed only by the overhead factor.
- **Fixed recurrent state** for hybrid models (below).
- **Workspace** that is not weights or cache: measured working buffers for
  music engines, the whole vision projector for a single-node GGUF vision
  runner, and native video or separation workloads, which are charged as one
  complete reservation rather than as proportional layer shards.

**GGUF cache geometry.** Hybrid models mix attention layers with recurrent
layers, and a card's base-model config can miscount them. A `GgufCacheGeometry`
(`shared/models/gguf_memory.py`) describes the selected artifact's real layers
and widths, read from the GGUF header:

- **Qwen3.5** layouts charge attention cache for the attention layers (and the
  embedded multi-token-prediction layers, when the served instance uses them),
  plus FP32 recurrent state multiplied by the llama-server slot count and by
  the speculative rollback rows.
- **Qwen 4** (`qwen4exp`) adds one indexer key row per token on its
  sparse-attention layers, keeps the Qwen3.5 recurrent widths on its linear
  layers, and adds one model-wide n-gram history row. The header vector this
  needs cannot travel in the signed header evidence, so a signed Qwen 4 card
  declares its geometry, and Skulk's own header reader resolves it for a card
  added from Hugging Face.

Any other architecture has no mapping and never borrows one. How the signed
registry delivers header evidence is on the [model catalog](./model-catalog.md)
page.

**Settings travel with the placement.** Each node advertises its effective
engine cache settings (`NodeResources.engine_memory_settings`) and its
llama-server slot settings (`NodeResources.llama_server_settings`). Placement
stamps the values it admitted against onto each shard (`memory_settings`,
`llama_server_settings`). A node with a recurrent GGUF model and no observed
llama-server settings is refused rather than guessed. The worker and the
llama-server runner compare the stamp with the node's current settings and
refuse to load if they changed, because the admission was for the old ones.

### 5. Reservations: memory telemetry cannot show yet

Telemetry lags. Two placements made a second apart would both see the same
untouched free memory. So before every placement the master builds its memory
inputs net of what it has already committed (`_reserved_placement_inputs` in
`master/main.py`, using `reserve_system_ram_usage` and `reserve_instance_vram`
in `master/placement_utils.py`):

- **What counts as committed.** Every indexed instance, plus instances the
  master has emitted but not yet seen echoed back as indexed events
  (`_pending_instance_reservations`), plus placements the steward has reserved
  for approved actions.
- **Discrete VRAM.** Each committed GPU shard's footprint, at its stamped
  context window, comes off 90% of the card's total; the usable figure is the
  smaller of that remainder and the observed free VRAM. Observed use already
  includes loaded models, so this never subtracts a loaded model twice.
- **System RAM.** The same for shards that live in system RAM, against the
  75% working-set ceiling. Fixed-window engines are charged at their stamped
  window; MLX, which grows its cache per request, is charged at the 8,192-token
  admission floor. A placement whose load cannot show in telemetry yet
  (awaiting its echo, still loading, or loaded less than 5 seconds ago) is also
  taken off the observed free figure.
- **AMD unified-memory APUs.** The GPU pool is derived from the already
  reserved RAM figure. A loaded Vulkan shard on such a node sits in the BIOS
  VRAM carve-out, which the observed VRAM use already accounts for, so once it
  has loaded it is not charged against host RAM as well.
- **Engine packages** can report what a load really takes
  (`EnginePackageNeedStated`, kept in `State.engine_package_needs`); a larger
  stated figure replaces the estimate for that runner. It can only raise a
  reservation.
- **RPC placements** are observation-only: llama.cpp picks the per-device split
  at runtime, so there is no concrete per-node share to reserve.

Native music and separation admission use the same reservations with their own
three-pool phase budgets; see [Music and source separation](./music-and-separation.md).

### 6. Choosing one cycle

Among the cycles that fit, the planner keeps the ones with the **fewest
nodes**, so a model that fits on one machine is never split. An RDMA (`MlxJaccl`)
request keeps only cycles connected by RDMA. Cycles containing a leaf node (a
node with at most one neighbour) are preferred. Then one cycle wins by, in
order:

1. how early in the engine order an engine common to the cycle appears,
2. not falling back to an engine package that nobody chose,
3. how much of the model the cycle's nodes have already downloaded,
4. whether the engine is installed already rather than installed on demand,
5. total free memory.

A single-node result is always a pipeline placement on the ordinary ring
shape, whatever was requested.

### 7. Splitting the model

- **Pipeline.** Each node gets a contiguous range of layers, in proportion to
  its usable memory (largest-remainder rounding, at least one layer each). The
  split weights nodes by the same capped figure admission uses, so a node with
  plenty of free RAM but a small GPU ceiling is not handed more than it can
  wire. Admission checks the exact post-rounding layer counts, so an extra
  layer from rounding cannot slip past.
- **`max_pipeline_split_layer`.** Some architectures' last layers reuse the KV
  cache of earlier layers, so the last rank must own all of them. A card caps
  where the final split boundary may fall; `allocate_pipeline_layers` moves
  boundaries left when needed and refuses a width that cannot fit before the
  cap. This is a hard constraint, checked before the ordinary memory check.
- **CFG-parallel image models** with an even number of nodes run two mirrored
  pipelines, one per prompt.
- **Tensor.** Every node holds all layers and an even share of each weight
  matrix. It requires a card that supports tensor parallelism and a width that
  divides the hidden size and the KV head count.
- **llama.cpp RPC pooling.** For a GGUF model that fits no single node but fits
  several `llama_server` nodes together, the planner makes one **driver** (runs
  `llama-server` and reads the file) and **donors** (each run an RPC server that
  lends GPU memory). Skulk assigns no layers: llama.cpp splits weights and cache
  across the pooled devices itself. The driver is the node with the most usable
  VRAM after any projector reservation, with model locality as the tie-break.
  Each donor's address is chosen from the connections actually observed between
  the pair, fastest interconnect first, and must be routable (link-local and
  loopback addresses are refused). A vision model's projector is reserved on
  the driver, which is the only node that sees images.
- **Native single-host workloads** (native music, separation, MLX video) get one
  complete shard.

### 8. Stamping the decision

The new instance records everything a worker or a later repair needs, so no
node ever recomputes a decision from its own, possibly different, view:

- On each shard: the **resolved backend** (`resolved_backend`), the exact
  engine build where one matters (`resolved_engine_build`, for native engines,
  vLLM, Comfy and engine packages), and the memory and slot settings above.
  The worker dispatches its runner from this stamp. Only when a shard has no
  stamp does it fall back to resolving locally, with the same compatibility and
  signed-mapping checks the master uses.
- On the instance: the **context window** (`context_token_limit`) and the
  caller's requested window (`requested_context_tokens`), the caller's
  exclusions (`excluded_nodes`, `excluded_install_ids`), the launch's engine
  order, the steward marker (`system_role`), and each node's stable install ID
  (`host_install_ids`), which lets [restart recovery](./restart-recovery.md)
  recognize a machine that comes back under a new node ID.
- Connection details for the chosen shape: ring host addresses and a port for
  MLX, the RDMA device matrix and coordinator for `MlxJaccl`, or the donor
  endpoints for RPC.

For a `PlaceInstance`, the instance ID is the command ID, so a client can match
its acknowledgement to exactly one instance. An exact `CreateInstance` keeps
the instance ID the caller chose and gets its own command ID; the API returns
both, and a client must look the instance up by its instance ID.

### 9. Context window sizing

The context window is the most configuration-specific part of the fit, so it
gets its own rules (`instance_context_token_limit` and `served_context_window`):

- **The admission floor.** A node is admitted only if it can hold cache for
  8,192 tokens (`KV_CONTEXT_BUDGET_TOKENS`), or for the window the caller asked
  for when it asked for one. Every placement can therefore serve at least that.
- **The ceiling.** For each hosting node, the master works out how many tokens
  of cache fit after the shard's weights, overhead and fixed costs, takes the
  smallest across nodes (the smallest node fails first), and caps it at the
  card's maximum context.
- **Engines that reserve at load.** In-process llama.cpp, llama-server, vLLM
  and engine packages commit their whole window's memory when they load. MLX
  grows its cache per request. For the reserving engines:
  - On discrete VRAM the ceiling comes from the VRAM pool admission used.
  - Everywhere the window lands in system RAM (Apple unified memory, an AMD
    APU whose load also takes host pages, a CPU lane), it is sized from the
    live free RAM the master just admitted against, less a 10% headroom,
    capped at the working-set ceiling, and never below the floor. With no live
    reading, it stays at the floor.
  - When the fit cannot be computed (no KV metadata, or an RPC placement), the
    window clamps to the floor rather than trusting the card's maximum.
  - vLLM is capped at 32,768 tokens, because it captures and optimizes its whole
    declared window at start-up and a very large window turns minutes of
    start-up into an hour.
- **The default is not the ceiling.** A reserving engine given no window gets
  the fleet default (32,768 unless changed in Settings), bounded by the
  ceiling. MLX keeps the full ceiling. A caller may ask for any window up to
  the ceiling (`context_tokens` on `POST /place_instance`); it is honored
  exactly or refused with the ceiling named, never silently changed.
- **One stamped value.** Every rank reads the stamped window rather than
  recomputing it. Ranks of a multi-node model must reach identical admission
  verdicts, or their collective operations deadlock.

Placement previews show the ceiling, the default, whether the engine reserves
at load, the per-token cache cost and any estimate notes, so the memory a
window costs is visible before launch.

### 10. The worker's final guard

The master decides on telemetry that may be seconds old. The worker checks
again with **local, current** memory just before it commits, using the same
estimator and the shard's stamped backend, settings and window
(`_local_shard_fit_error` in `worker/main.py`):

- once when the runner is created, and again when the load is dispatched,
  which is the last point where other models' loads on the node are visible;
- on Apple Silicon, against the GPU-wireable figure (total minus wired,
  anonymous and compressed memory), capped at the working-set ceiling, rather
  than an "available" figure that counts file cache as used;
- on a discrete GPU, against local usable VRAM; on an AMD APU a reserving
  engine that allocates host pages is checked against host RAM as well, except
  a Vulkan engine, which fills the carve-out first;
- refusing only when the footprint exceeds usable memory by more than 10%,
  since the estimate is already padded and gossip lags slightly;
- refusing if the node's engine or cache settings changed since placement.

For an engine package, the worker asks the package's adapter what this exact
load needs and checks the larger of that and the admitted figure. If the load
goes ahead with a larger figure, it reports it (`EnginePackageNeedStated`) so
later placements reserve it.

RPC placements skip the guard (the driver's shard nominally spans the whole
model, which llama.cpp then splits), and native music has its own preparation
and guard ([Music and source separation](./music-and-separation.md)).

When the guard has refused the same instance three times within a minute (the
runner crash breaker, which counts crashes and refusals together), the worker
sends `RefuseInstancePlacement` to the master.

### 11. Refusals and repair

```mermaid
flowchart LR
  R["RefuseInstancePlacement"] --> E{"engine<br/>refusal?"}
  E -- yes --> Same["Same width,<br/>refusing build off offer,<br/>same nodes first"]
  E -- "no (memory)" --> W["One node wider"]
  W -- "cannot place" --> A["Width 1,<br/>refusing node excluded"]
  A -- "refused again" --> Stop["Tear down,<br/>record failure"]
```

Every repair deletes the refused instance, records an `InstanceFailureRecorded`
entry with code `placement_failed`, and places again with the instance's
original intent: its exclusions, steward marker, requested window and engine
order are copied onto the new command.

- **Memory refusal.** The master re-places the model one node wider, so every
  node holds a smaller share (`replacement_command_for_refused_instance`). On a
  mixed fleet a wider cycle may be impossible (an MLX model cannot add a Linux
  node), so if that fails the master places it anywhere at width one with the
  refusing node excluded (`fallback_command_for_refused_instance`). If that
  fallback is itself refused, the master gives up. Each refusal is handled
  once, however many ranks report it.
- **Engine refusal.** When an engine package refuses a model (the refusal
  carries an `engine_refusal_code`), the master places it at the same width
  with that build, and every build that refused earlier in the same chain, off
  offer, trying the same nodes first (`_replace_engine_refused_instance`).
  Only an `unsupported_model` refusal is remembered across placements.
- **Download failure.** An instance stuck because a node's download failed is
  re-placed at the same width without the failed nodes, and each later hop also
  excludes nodes that failed earlier in the chain, so recovery cannot cycle
  (`_recover_download_failed_instances`).
- **Node loss.** An instance on a node that has gone is torn down. Bringing it
  back when its machines return is [restart recovery](./restart-recovery.md).
- **Repair keeps transient failures transient.** The exclusions recorded on a
  repaired instance are the caller's original ones; nodes excluded only
  because they failed this time are passed to the search but not stamped, so
  one bad moment does not become a permanent operator choice.

A worker that cannot run its instance for other reasons (repeated runner
crashes, a trust failure) sends `FailInstance`; the master records the failure
and deletes the instance without re-placing it. See
[workers and runners](./workers-and-runners.md).

### 12. Dry runs, previews and the assessment

- **The API's dry run.** `POST /place_instance` runs the same `place_instance`
  against the API node's own replicated view before sending the command, so an
  impossible placement gets a 400 with the reason and a stable category in the
  `X-Skulk-Placement-Failure` header. While telemetry is still arriving it
  waits up to 15 seconds, then answers 503. The master stays the authority: it
  holds reservations the API node cannot see, and if it refuses after the API
  acknowledged, the failure is recorded as `placement_failed` under the
  acknowledged instance ID.
- **Previews.** `GET /instance/previews` runs the planner for every sharding,
  shape and width, returns each result or its error, and adds every other
  single host that would also pass, marked `alternative`. A preview explains
  the planner's current choice; it reserves nothing and a launch re-plans.
- **The assessment.** `GET /models/assessment` (and the steward's
  `assess_inference` tool) answers "can this cluster serve this text workload,
  and if not, what external machine would?" without placing anything
  (`assess_inference` in `master/inference_assessment.py`). It runs the real
  planner against current reservations, counts ready instances first, treats
  llama-server slots as one shared context pool and other engines as serial
  replicas, refuses to use telemetry older than a minute or two, and sizes
  hypothetical external hosts by running the planner on an imaginary node.
  Its answer is `local`, `external_required`, `blocked` or
  `insufficient_evidence`, and it states that feasibility is an estimate, not
  an observed load.

## Where the code is

| Module | What it does |
|---|---|
| `master/placement.py` | `place_instance` (the planner), `add_instance_to_placements` (exact instances), engine eligibility (`_card_platform_backends`), engine order and package filters, context stamping (`served_context_window`), repair command builders, placement errors |
| `master/placement_utils.py` | Memory pools (`usable_vram_by_node`, unified-memory classifiers), reservations (`reserve_instance_vram`, `reserve_system_ram_usage`), the per-cycle memory filter (`filter_cycles_by_memory`), layer allocation, shard assignments for every shape, ring/RDMA/RPC address selection |
| `master/main.py` | Runs placement in the command loop; builds reserved memory inputs; handles `RefuseInstancePlacement`, `FailInstance`, download-failure recovery and engine refusal; keeps engine orders and pending reservations |
| `master/inference_assessment.py` | The read-only workload assessment |
| `shared/models/memory_estimate.py` | The shared estimator: footprints, KV cost, overhead factors, working-set fractions, context ceiling, which engines reserve at load |
| `shared/models/gguf_memory.py` | `GgufCacheGeometry` and the Qwen3.5 and Qwen 4 header mappings |
| `shared/models/engine_memory_settings.py` | `EngineMemorySettings`: a node's effective cache settings and an engine package's declared overhead |
| `shared/backends.py` | Backend tag vocabulary, platform compatibility, multi-node engines, `resolve_node_backend` |
| `shared/types/engine_orders.py` | Engine order layering and validation |
| `shared/types/worker/instances.py` | Instance types and the fields placement stamps |
| `worker/main.py` | The worker's local fit guard, engine-need query, and refusal |
| `worker/runner/bootstrap.py` | Runner dispatch from the stamped backend, with the local fallback |
| `api/main.py` | `POST /place_instance` dry run, `POST /instance`, previews, the assessment endpoint |

## What it stores

| What | Where | Owner |
|---|---|---|
| Placed instances, with every stamp above | `State.instances` | Master, through `InstanceCreated` / `InstanceDeleted` |
| Why placements ended (newest 64) | `State.instance_failures` | Master, through `InstanceFailureRecorded` |
| Person-set engine orders, by model name | `State.model_engine_orders`; also saved on each node | Master, through `ModelEngineOrderChanged` |
| What engine packages said a load needs, by runner | `State.engine_package_needs` | Worker reports, master indexes `EnginePackageNeedStated` |
| Placements not yet echoed, steward reservations | Master memory (`_pending_instance_reservations`, `_steward_reserved_placements`) | Master; lost on failover, where the indexed instances take over |
| When each runner reported loaded | Master memory (`_runner_loaded_at`) | Master, for the 5-second settle |
| Repair bookkeeping: refusals handled, fallback hops used, download-failure and engine-refusal chains | Master memory | Master |
| Fleet served context default | `inference.served_context_tokens` in `skulk.yaml` | Settings, converged across nodes |

Placement keeps no state of its own beyond these; its memory, resource and
download inputs are read fresh from the telemetry view each time.

## How it connects

- **Commands in:** `PlaceInstance`, `CreateInstance`, `DeleteInstance`,
  `FailInstance`, `RefuseInstancePlacement`, `SetModelEngineOrder`
  (`COMMANDS` topic).
- **Events out:** `InstanceCreated`, `InstanceDeleted`,
  `InstanceFailureRecorded`, `ModelEngineOrderChanged`, and
  `TaskStatusUpdated` to cancel tasks of a deleted instance
  (`GLOBAL_EVENTS`). Deleting an instance also sends `CancelDownload` for
  downloads no longer needed (`DOWNLOAD_COMMANDS`). See
  [state and events](./state-and-events.md).
- **Telemetry in:** `NodeResources`, memory and accelerator readings, download
  progress. See [node facts](./node-facts.md) and
  [cluster](./cluster.md).
- **Endpoints:** `POST /place_instance`, `POST /instance`,
  `GET /instance/previews`, `GET /instance/placement`,
  `GET /models/assessment`, `GET /models/engine-orders`,
  `PUT`/`DELETE /models/engine-order`. `GET /models/requirements` gives
  advisory whole-model sizing from the same estimator without placing. All are
  in the [API guide](../api-guide.md).
- **Other parts:** [engines](./engines.md) (what each engine does with its
  stamped settings), [add-on engines](./add-on-engines.md),
  [model catalog](./model-catalog.md) (cards, registry mappings, the card
  identity and code authorization the master rechecks before placing),
  [Music and source separation](./music-and-separation.md) (native music and separation admission),
  [steward](./steward.md) (keeps its own placement and approves placements
  through this planner), [restart recovery](./restart-recovery.md),
  [workers and runners](./workers-and-runners.md),
  [networking](./networking.md) (the data-plane isolation signal).

## Rules it keeps

- **Compatible untested hardware stays eligible.** Missing, stale or failed
  qualification never removes a backend; only real technical requirements
  (engine, build targets, implemented operations, memory) do. Testing is how
  Foxlight gains confidence, not how it decides who may run a model.
- **Memory fit is worked out for the actual configuration.** The planner,
  reservations, context sizing, previews, the assessment and the worker guard
  all call the same estimator with the same resolved backend and stamped
  settings. If they disagreed, the master would admit loads the worker refuses,
  or the worker would load what the master thought impossible.
- **Model truth stays on the card; platform truth stays in code.** A runner's
  current gaps are subtracted in `platform_compatible_backends`, never written
  onto cards, so cards do not shrink to today's platform.
- **An order only ranks.** Engine orders, card preferences and the built-in
  fallback choose among eligible engines; none of them can make a model
  impossible to place.
- **The master decides once and stamps it.** Backend, build, settings and
  context window are computed by the master and read by every rank, so
  multi-node ranks reach identical verdicts and never deadlock on disagreement.
- **Memory is promised once.** Placements not yet visible in telemetry are
  reserved, and loaded ones are never subtracted twice.
- **A requested window is honored exactly or refused.** Skulk never silently
  serves a different context than the one asked for.
- **Refusal is recoverable and bounded.** A memory refusal widens, then falls
  back once; an engine refusal moves to the next engine with every refusing
  build kept off offer; a download failure excludes the failed nodes. Each
  chain ends.
- **A system placement never runs on an engine package.** The steward needs
  tools, which package chat does not carry.

## Limits

- **The estimate is a planning figure, not a measurement.** Weights are exact,
  but overhead factors are measured margins and the cache is sized for an
  assumed window. Unknown cache geometry is covered only by the overhead
  margin. The worker guard and its 10% tolerance are the backstop.
- **Concurrency is not a placement input.** The planner ranks engines by order
  and fit, not by expected load. The assessment is where concurrency is
  considered, and it treats engines other than llama-server as serial.
- **RPC placements are not reserved per node** and skip the worker guard; a
  real misfit shows up as a load failure.
- **Freed memory is not credited early.** After a model is deleted, the next
  placement waits for telemetry to show the memory free. The grace period that
  would credit it sooner is zero.
- **vLLM windows are capped at 32,768 tokens** until admission models vLLM's
  start-up cost.
- **Tensor sharding checks** are a simple divisibility rule on hidden size and
  KV heads. One model (`mlx-community/DeepSeek-V3.1-8bit`) is refused pipeline
  sharding by name.
- **Placements after failover** start without the old master's in-memory
  pending reservations; for a few seconds the new master relies on the indexed
  instances and telemetry alone.
- **Knobs worth knowing:** `inference.served_context_tokens` (fleet default
  window), per-placement `context_tokens`, `excluded_nodes`, `engine_order`,
  per-model engine orders, and the per-node engine settings that feed
  `EngineMemorySettings` and `llama_server_settings`. Constants and the exact
  admission arithmetic are in the
  [architecture reference](../architecture-reference.md#models--placement).
