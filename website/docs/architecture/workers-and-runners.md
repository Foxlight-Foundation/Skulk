---
id: workers-and-runners
title: Workers and runners
---

<!-- Copyright 2025 Foxlight Foundation -->

Once the master has placed a model, the work moves to the nodes it chose. On
each of them the **worker** downloads what is missing, starts a **runner** (a
separate process that drives one engine for one shard of the model), walks it
through connecting, loading and warming up, and then hands it tasks. The runner
streams its output straight to the API node that took the request. This page
covers that path: the worker's planning loop, runner processes and their
supervision, the shared dispatch loop the served engines use, how output leaves
a runner, and how a model runs across several machines.

## How it works

### The worker reacts to state

Every node runs a worker unless it was started with `--no-worker`. The worker
keeps its own copy of the cluster `State`, rebuilt by applying the master's
indexed events as they arrive (`Worker._event_applier`). It never decides where
models go; it only works out what this node should do next given that state.

Ten times a second, `Worker.plan_step` calls the pure function
`worker/plan.py::plan`. It looks at the local runners, the instances, every
runner's status across the cluster, the tasks, and download progress, and
returns at most one task, chosen in this order:

1. **Shut down** a local runner whose instance is gone, whose own process
   failed in a way worth retrying, or whose peer runner on another node failed.
2. **Cancel** a task the cluster marked cancelled.
3. **Create a runner** for a shard assigned to this node that has none.
4. **Download** the model for an idle runner that has no download under way.
5. **Install an engine** the shard needs and this node only offers on demand,
   alongside the download.
6. **Connect to the group** for a multi-node instance.
7. **Load the model**, once every node's download is complete and (for
   multi-node) every rank has connected.
8. **Warm up**, once every rank has loaded.
9. **Dispatch** a pending inference task, once every rank of its instance is
   ready and any input media for it has arrived and been verified.

Because the function has no side effects, the same inputs always give the same
answer, and the planning rules are tested without processes. The worker then
records the chosen task as a `TaskCreated` event and carries it out.

Before planning, each tick also gives up on instances that cannot recover
(see [Failure handling](#failure-handling)), and holds planning briefly while
stale download records from a startup cleanup round-trip through the master,
for at most about 30 seconds (`_STALE_RESET_MAX_WAIT_TICKS`).

### A runner's lifecycle

```mermaid
stateDiagram-v2
  [*] --> Idle: CreateRunner
  Idle --> Connecting: ConnectToGroup (multi-node MLX)
  Connecting --> Connected
  Connected --> Loading: LoadModel
  Idle --> Loading: LoadModel (single node)
  Loading --> Loaded
  Loaded --> WarmingUp: StartWarmup
  WarmingUp --> Ready
  Loading --> Ready: served engines
  Ready --> Running: task dispatched
  Running --> Ready: all tasks done
  Ready --> ShuttingDown: Shutdown
  ShuttingDown --> Shutdown
  Shutdown --> [*]
```

Any state can end in `RunnerFailed`. The statuses are the `Runner*` types in
`shared/types/worker/runners.py`; each change is sent as a
`RunnerStatusUpdated` event, so every node sees every runner's status in
`State.runners`. That is how one rank knows when its peers are ready.

The ordering for a multi-node MLX instance matters because the group can only
form when everyone is listening. Ranks other than the last connect as soon as
every runner of the instance has reported; the last rank connects only once all
the others are already connecting. Loading waits until every rank is connected.
For warmup, the non-zero ranks start first and rank 0 starts once the others are
warming up, so the synthetic warmup request finds every rank in its collective.
Gemma 4 skips distributed warmup, so its ranks advance independently
(`_uses_independent_distributed_warmup`, matched by the runner).

Served engines (llama-server, vLLM, Comfy and the other subprocess-backed
engines) go from `Loading` straight to `Ready`; the worker plans no warmup for
them.

### Downloads at the worker

When the plan says a runner needs its model, the worker first checks whether a
complete copy, with any declared companion files, is already on disk
(`installed_artifact_in_path`). If so it announces the download as complete
itself. Otherwise it sends `StartDownload` on the `DOWNLOAD_COMMANDS` topic to
its own node's **download coordinator** (`download/coordinator.py`). Repeated
download plans for the same model are spaced by an exponential backoff (0.5 s
doubling to 10 s) before any event is written, so a failing model cannot flood
the event log.

The download coordinator is a separate node component, not part of the worker.
It owns one task per model being fetched, gives each attempt a fresh
`DownloadAttemptId`, and reports progress in two places:

- **In-progress readings** go on the telemetry plane, thinned to roughly every
  5% of progress (at most once a second, at least every 30 seconds). Losing one
  costs nothing because only the latest reading matters.
- **Pending, completed and failed** are decisions, so they go into the event log
  as `NodeDownloadProgress`.

A completed download is announced only after installation (hashing and the
installed card record) has finished, never when the bytes arrive. A failed
download stays failed for the placement that met it: the planner does not
retry it on its own. A retry (`RetryDownload`) clears the failure and starts a
new attempt; a worker sends one with the first download request of each new
placement, and `POST /download/start` sends one. Whether the bytes come from the model store or
straight from Hugging Face is decided by the downloader the coordinator was built
with; see [Model store](./model-store.md) for staging, store reachability,
eviction and reconciliation.

The coordinator also handles two cluster-wide commands that ride the same topic:
`SyncConfig` (write the cluster's `skulk.yaml` and apply runtime settings) and
`RestartNode`. It runs on every node started without `--no-downloads`, including
management nodes with no worker.

### Starting a runner

`CreateRunner` is handled under a lock that also covers staging eviction, so a
model directory cannot be evicted between planning a runner and registering it
(`_plan_next_task_with_staging_guard`). Before any process starts, the worker:

1. Checks that the model card is still authorized to run here
   (`_require_worker_model_execution_identity`).
2. Runs the **local fit guard** (`_local_shard_fit_error`): it estimates the
   shard's footprint with the same estimator the master used, and compares it
   with memory measured now on this machine (usable VRAM on a discrete GPU, or
   GPU-wireable RAM capped at the working-set ceiling on unified memory). It
   allows the estimate to exceed what is free by 10% (`LOAD_FIT_TOLERANCE`),
   because the estimate is already padded and the master admitted on a gossiped
   figure that can differ slightly. It also refuses if the engine or cache
   settings on the node changed since placement. RPC placements skip this guard
   because llama.cpp decides the split at load.
3. Builds a `RunnerSupervisor` and starts its process.

Native separation and native music runners first prepare a verified engine
context off the event loop and only then create the supervisor; see
[Media](./media.md).

The fit guard runs again when `LoadModel` is dispatched, the last point at which
memory reflects other models that loaded since. For an add-on engine, the worker
also asks the engine how much this exact load needs, checks the larger of that
and the admitted figure, and tells the master with `EnginePackageNeedStated` so
later placements on this node account for it (see
[Add-on engines](./add-on-engines.md)). At load the worker also checks that the
model's files are complete and match the installed card record.

### Inside a runner process

```mermaid
flowchart LR
  subgraph Parent["Skulk process"]
    W["Worker"] --> S["RunnerSupervisor"]
  end
  S -- "tasks, cancels,<br/>realtime audio" --> R
  R -- "events,<br/>diagnostics" --> S
  subgraph R["Runner process (spawned)"]
    E["Engine runner<br/><sub>chosen by bootstrap</sub>"]
  end
  E -.-> X["Engine server<br/><sub>llama-server, vLLM,<br/>ComfyUI, add-on</sub>"]
  S -- "DATA, TRACE_DATA" --> API["Owning API node"]
  S -- "control events" --> M["Master"]
```

Each runner is a `multiprocessing.Process` started with the `spawn` method and
`daemon=True`, so a crash, hang or out-of-memory kill in one model cannot take
down the node, the API or a co-hosted model store. The shipped systemd unit sets
`OOMPolicy=continue` so that Linux killing a runner for memory does not make
systemd stop the whole service.

The supervisor talks to the process over five multiprocessing queues
(`mp_channel`): tasks in (bounded at 256), cancellations in, realtime audio
frames in (bounded at 256), events out, and local diagnostics out (bounded at
256). Diagnostics stay on the node and feed the runner flight recorder; see
[Diagnostics](./diagnostics.md).

The process starts in `bootstrap.py::entrypoint`, which:

- installs SIGTERM and SIGINT handlers that ask the load loop to stop and raise
  inside the runner, so cleanup still runs;
- installs `SIGUSR1` to dump the runner's Python stacks to the log;
- starts a **parent-death watchdog**: on POSIX a thread notices when the
  parent's process ID changes (the worker was killed) and exits; on Windows it
  waits on a `SYNCHRONIZE` handle to the parent;
- raises the open-file limit to at least 2048 on POSIX;
- sets `MLX_METAL_FAST_SYNCH` for this model (see
  [Per-model runtime settings](#per-model-runtime-settings));
- re-checks that the card is authorized, then **chooses the runner**.

Choosing the runner follows the shard, in this order: an installed or awaited
add-on engine package; then separation, music, video and image models by their
own engines; embeddings; speech (`mlx_audio`); an RPC donor shard; and finally
text by engine: in-process `llama_cpp`, `llama_server`, `vllm`, or MLX by
default. The engine comes from the backend the master stamped on the shard
(`resolved_backend`); only an unstamped shard falls back to a local probe of
the card's compatible backends against this node's backends
(`_resolve_text_engine`). A backend this build does not know is refused with a
reason rather than silently handed to MLX. Each engine is described on
[Built-in engines](./engines.md) and [Add-on engines](./add-on-engines.md).

Whatever happens, the runner's `finally` releases Metal memory on macOS
(clearing the MLX cache) and closes its queues. An exception becomes a
`RunnerFailed` status with the error message.

### Tasks, acknowledgement and cancellation

`RunnerSupervisor.start_task` sends a task and waits for the runner's
`TaskAcknowledged`. The planning loop awaits this, so the worker plans nothing
else until the runner has accepted the task. That is why every runner
acknowledges on admission, before any slow work, and why a repeated task is
still acknowledged: an unanswered task would stop the node's worker. If the
runner dies, the supervisor releases every waiter.

The supervisor keeps sets of tasks in progress, completed, cancelled and failed,
and refuses to resubmit a task it has already finished or failed. A task's
terminal status is forwarded to the master at most once.

Cancellation travels as state, not as a call. The API asks the master to cancel;
the master marks the task `Cancelled`; the worker's plan emits `CancelTask`; the
supervisor puts the task ID on the cancel queue. If that queue blocks for half a
second, the supervisor checks whether the runner is still alive. When a runner
reports a cancelled task, the supervisor also emits `TaskDeleted`.

### The shared dispatch loop

Engines that serve requests through a loop of their own use one mixin,
`ServedConcurrentDispatch` (`worker/runner/served_concurrency.py`): llama-server,
vLLM, in-process llama.cpp, ComfyUI, MLX video, stable-diffusion.cpp, audio.cpp,
ACE-Step, Demucs and the add-on engine runner. It:

- **acknowledges each generation on admission**, then runs it on a thread pool
  whose width is the engine's concurrency;
- **caps submitted work** with a semaphore of the same width, because a bare
  thread pool has an unbounded queue;
- runs lifecycle tasks (`LoadModel`) inline, sending `Complete` before `Ready`
  because the supervisor expects the runner to be in an active state when a
  terminal status arrives;
- tracks the in-flight count and flips the runner between `Ready` and
  `Running`;
- records the in-flight count at admission, which the
  [performance envelopes](./diagnostics.md) use to chart throughput against
  concurrency;
- **checks the engine server every 2 seconds** while idle, and before every
  new or queued task, so a server that died ends the runner instead of leaving
  it advertising `Ready`;
- on `Shutdown`, cancels everything in flight, fails or cancels queued work,
  drains the pool and tears the server down (subprocess engines tear down
  before draining, to break threads stuck on HTTP reads, and again after).

There are two admission styles. Without queueing, the loop reads one task past
its permits and then blocks until a slot frees. With `queue_admitted=True`, the
loop keeps reading: excess generations wait, acknowledged, in the loop's own
first-in, first-out queue, where a cancel can remove them before they ever run.
Long single-slot jobs (renders, music, separation, add-on engines) queue, some
with a cap (8 for native images, 4 for ACE-Step and Demucs, 256 for add-on
engines); a generation past the cap fails at once. The built-in text engines do
not queue and apply backpressure instead.

The MLX text runner has its own loop (`worker/runner/llm_inference/runner.py`)
that batches generations inside the engine; see
[Text inference](./text-inference.md).

### How output leaves a runner

Runners emit everything as events on their one outgoing queue. The supervisor
sorts them (`RunnerSupervisor._emit`):

- **Generated output** (`ChunkGenerated`) becomes a `DataChunk` on the `DATA`
  topic, addressed to the API node that owns the command (`owner_node`, carried
  on the task). Each command's stream is `started`, then any number of `chunk`
  frames, then exactly one terminal frame (`completed`, `failed` or
  `cancelled`), each with a sequence number so the API can put them in order.
  If a task ends with no terminal frame of its own (a cancel, a failure, a
  timeout, or a completion with no payload), the supervisor sends one when the
  terminal task status arrives.
- **Finished media** (a video container, music or separation result) is handed
  to the worker, which sends the file to the owning API on `OUTPUT_MEDIA`; the
  terminal `DATA` frame tells the API to expect it. See [Media](./media.md).
- **Traces** become one `TRACE_DATA` packet per rank, addressed to the owning
  API, which merges the ranks.
- **Everything else** (runner status, task status, failures) goes on the
  ordered control plane to the master.

Only one rank of a distributed instance publishes on `DATA`: rank 0 for text,
the primary output stage for image models. Independent publishers cannot keep a
stream's lifecycle in order. If a non-output rank dies mid-task, its supervisor
fails the task with `TaskFailed` on the control plane instead, so the owning API
still ends the stream. If the output rank's process dies, its supervisor emits
an error chunk itself.

### Liveness and wedge detection

A runner can stop working in ways its process cannot report. Each has its own
guard:

| Failure | Guard | Result |
|---|---|---|
| Process exits | Supervisor's 5-second liveness check, and the end of its event stream | `RunnerFailed` with the exit code or signal |
| Frozen before its first status report | `_RUNNER_FIRST_REPORT_DEADLINE_SECONDS`, 120 s from spawn | Worker gives the instance up |
| MLX group never forms | `deadline_watchdog` around group init, 120 s (`SKULK_GROUP_CONNECT_DEADLINE_SECONDS`) | Runner exits with the wedge code |
| Warmup stuck in a faulted Metal eval | `deadline_watchdog` around warmup, 300 s (`SKULK_WARMUP_DEADLINE_SECONDS`) | Runner exits with the wedge code |
| A pipeline collective hangs | `eval_with_timeout` around each pipeline `mx.eval`, 60 s (`SKULK_PIPELINE_EVAL_TIMEOUT_SECONDS`) | Runner exits with code 1 |
| Engine server died while idle | Dispatch loop's 2-second server check | Runner fails |

A wedged Metal eval blocks inside the driver at 0% CPU and cannot be
interrupted, so the watchdogs are threads that end the process with
`os._exit`. The wedge exit code is 86 (`WEDGE_EXIT_CODE`). The supervisor turns
it into a `RunnerFailed` message carrying the `gpu-wedge-deadline` marker, and
the worker gives that instance up without relaunching, because exiting out of a
faulted Metal eval can leave wired GPU memory behind that only a reboot
reclaims, and every relaunch would leak more.

### Failure handling

What the worker does with a failed runner depends on why it failed
(`plan._retried_on_failure` and `Worker.plan_step`):

- **Terminal failures** are given up at once, because a relaunch would fail the
  same way: a GPU wedge, a model the node may not run, incomplete model files, a
  missing on-demand engine, or an engine this build does not know. The worker
  sends `FailInstance` with a classified error code; the master records why the
  instance failed and then deletes it.
- **An add-on engine refusing the load** sends `RefuseInstancePlacement` with the
  engine's refusal code, and the master places the model again on another
  engine.
- **The local fit guard refusing** also sends `RefuseInstancePlacement`, and the
  master re-places the model one node wider rather than letting it vanish.
- **Any other crash** is retried: the worker shuts the runner down, resets the
  node's download record for the model to pending, and the planner downloads (or
  finds) and starts it again. A crash circuit breaker (`CrashWindow`, 3 failures
  within 60 seconds per instance) stops the loop and sends `FailInstance`.

The breaker is edge-triggered: it fires once per crash loop and stays latched
while the instance lingers in state, so the worker never sends the same give-up
twice. A peer's failure on another node shuts the local runner of the same
instance down, so a multi-node instance fails as a whole.

### Shutting a runner down

The worker's `Shutdown` handling waits up to 15 seconds for the runner to report
its shutdown complete, then cancels the supervisor. The supervisor's teardown is
shielded from cancellation: it closes the queues, sends a cancel-all, joins the
process for a grace period (5 seconds; 45 for add-on engines; 50 for native
image engines, whose own cleanup takes longer), then sends SIGTERM, waits again,
and finally SIGKILL followed by one more five-second wait. That reaps the
process in practice, so memory is free before anything else is admitted
against it. A process stuck in the kernel (uninterruptible sleep, typically
in a GPU driver) can outlast even SIGKILL; the supervisor then logs an error
and leaves it unclosed rather than raise out of the teardown. Staged model files
are evicted only when the instance itself is gone.

Engine servers a runner starts are tied to its lifetime so a dead runner never
leaves one holding GPU memory:

- **Linux:** the server is started with `PR_SET_PDEATHSIG`, so the kernel kills
  it when the runner dies, and in its own process group so teardown can signal
  the whole tree.
- **macOS:** there is no death signal, so the runner starts the server through
  a small watchdog (`audio_cpp/parent_watchdog.py`) that ends the server's group
  when the runner disappears.
- **Windows:** the server is put in a Job Object with kill-on-close
  (`worker/runner/_windows_job.py`, through `server_job.py`), so the kernel ends
  it when the runner's handle closes.

Native subprocess owners (add-on engine adapters, MLX video, Demucs, ACE-Step,
video input preparation) stop their process groups through
`utils/process_groups.py`. It signals the group while keeping the leader
unreaped, so the group's ID cannot be reused by an unrelated process before the
signal lands, and never signals a group whose leader was already reaped.

Two engines can still leave an orphan behind, because the death signal only
reaches the direct child: vLLM's `EngineCore` grandchild and a ComfyUI server.
At worker startup, `sweep_orphaned_vllm_engines` and
`sweep_orphaned_comfy_servers` kill exactly those shapes when their parent is
init, before the node advertises capacity.

### Worker replacement during an election

When a new master is elected, the node replaces its worker and download
coordinator (`Node._elect_loop`). The old worker's `shutdown` cancels its whole
run, closes every event and media receiver it owns (even if cancellation came
during startup, before its receive loops had started, so an idle subscriber
cannot block the topic for its replacement), and waits until every runner
process has been reaped and native cleanup has finished. Only then does the new
worker start, with an empty `State` that fills from the new master's snapshot.
It recreates the runners the placements still call for, so serving resumes
after a gap about as long as a model load.

The replacement download coordinator is started only after the new worker has
attached its staging-capacity callback, so no store transfer slips past disk
admission in between. Same-node realtime audio from the API falls back to the
node-local `REALTIME_AUDIO` topic after a replacement, since the original
in-process channel closed with the old worker.

### Publishing what the node has

The worker runs the node's `InfoGatherer`, which samples the machine and emits
readings. The worker routes them (`_forward_info`):

- **Telemetry readings** (resources, memory, GPU metrics, disk, heartbeat every
  2 seconds, node resources every 60 seconds) go straight onto the telemetry
  plane. Nothing on the control plane can hold them up, so a busy event log
  never stops heartbeats.
- **Connectivity readings** (network interfaces, Thunderbolt) define the
  topology, so they go into the event log as `NodeGatheredInfo`. A separate
  publisher keeps at most one waiting value per kind, drops a value equal to the
  one already in flight or confirmed, and forgets its confirmations when a
  snapshot replaces state or the node itself times out, so the node can enrol
  again.

`NodeResources` comes from [Node facts](./node-facts.md), with the worker adding
what only it knows: verified native engine builds, live native music memory
samples from running runners, and the outcome of add-on engine loads. After a
model load on an add-on engine, or an engine install, it publishes fresh
resources at once rather than waiting a minute.

The worker also keeps the node's topology edges current: it probes peers'
advertised addresses and records live authenticated sessions as edges. See
[Cluster membership](./cluster.md).

### Multi-node execution

A model too large for one machine is split across several. Placement decides the
split and the instance type; the runners carry it out.

**Pipeline parallelism (MLX).** Each rank holds a contiguous range of layers
(`start_layer` to `end_layer`, `PipelineShardMetadata`).
`pipeline_auto_parallel` wraps the first and last layer of each rank's slice
(`PipelineFirstLayer`, `PipelineLastLayer` in `worker/engines/mlx/auto_parallel.py`).
For each forward pass:

1. Every rank but 0 receives the previous rank's activations
   (`mx.distributed.recv_like`).
2. The rank computes its layers.
3. It materializes the output with an `mx.eval` before sending, so the lazy MLX
   graph is committed and the send does not race the compute.
4. It sends to the next rank; during prefill sends can be queued and flushed
   together.
5. During decode, every rank all-gathers the last rank's output so all ranks
   continue in step.

Every one of those evals goes through `eval_with_timeout`, which is where a
stuck collective is caught.

**Tensor parallelism (MLX).** Every rank holds a slice of every layer: weight
matrices and KV heads are split across ranks (`TensorShardMetadata`), and
collectives combine the partial results. How each family's attention and MLP
projections are split is a per-family sharding strategy selected by model class
in `tensor_auto_parallel` (Llama, DeepSeek, MiniMax, GLM, Qwen, GPT-OSS, Step
3.5, NemotronH); an unsupported family is refused. The list is in the
[reference](../architecture-reference.md#pipeline-parallel-sharding-strategies).

**The MLX group.** `ConnectToGroup` runs `mx.distributed.init` with the backend
the instance names: `ring` over sockets for an `MlxRingInstance`, or `jaccl`
over RDMA for an `MlxJacclInstance`. The ring's addresses are chosen at
placement from the connections the cluster has observed between each pair,
Thunderbolt first, then Ethernet and Wi-Fi, with VPN overlay addresses last,
and never a session-only edge; see [Placement and memory](./placement-and-memory.md).
Ring init can block forever when a neighbor fails its handshake, which is why it
has a deadline; a fresh placement gets a new ring port.

**Speculative decoding across nodes.** A card can turn speculation off for
multi-node placements (`runtime.speculative_multi_node = false`). The decision
is made from the card and the world size alone, so every rank makes the same
choice and the collective schedule stays aligned. Which rank drafts is covered
in [Text inference](./text-inference.md).

**llama.cpp RPC.** A multi-node GGUF placement is a `LlamaRpcInstance`: one
**driver** node runs `llama-server` with `--rpc`, and each **donor** node runs
`ggml-rpc-server` on the endpoint placement stamped for it, lending its GPU
memory. llama.cpp splits weights and KV across the pooled devices itself, so a
donor's shard (`RpcDonorShardMetadata`) has no layers. The worker plan treats
the roles differently: donors never download, load, warm up or serve requests,
and report `Ready` once their server answers; the driver loads only when its
own download is complete and every donor is ready; there is no MLX group. If a
donor dies, its runner fails and the peer-failure rule tears the whole instance
down.

### Per-model runtime settings

`bootstrap.resolve_metal_fast_synch` decides `MLX_METAL_FAST_SYNCH` for each
runner, highest priority first: the operator's `--fast-synch` or
`--no-fast-synch`; the card's `runtime.metal_fast_synch`; off for any card that
declares speculative decoding (`mtp_heads`, `mtp_sidecar_repo` or
`assistant_model_repo`), because the flag collapses the speculative loop's many
small evals; and otherwise the cluster default, which is off. Plain decode
speed does not depend on it, and some models wedge at warmup with it on.

After loading, an MLX runner raises the Metal wired limit to the device's
recommended working set and caps MLX's freed-buffer cache at a tenth of that
working set (at least 512 MiB). Left alone, MLX lets that cache grow to about
one and a half times the working set, holding memory nothing else on the
machine can use. `SKULK_MLX_CACHE_LIMIT_MIB` overrides the cap per node; 0
disables the cache. During speculative decoding the runner also swaps
sliding-window caches for a buffered version that writes in place, so each
speculative round does not leave a slightly larger buffer behind.

## Where the code is

| Module | What it does |
|---|---|
| `worker/main.py` | `Worker`: applies events, the planning loop, runner creation and dispatch, fit guard, give-up and refusal, media ingress, resource publishing, staging guard, topology probing |
| `worker/plan.py` | The pure planning function that picks the next lifecycle task |
| `worker/runner/runner_supervisor.py` | `RunnerSupervisor`: spawns and supervises one runner process, routes its output, tears it down |
| `worker/runner/bootstrap.py` | Runner process entry point, engine choice, FAST_SYNCH, deadline watchdogs, parent-death watchdog |
| `worker/runner/served_concurrency.py` | `ServedConcurrentDispatch`, the shared bounded dispatch loop |
| `worker/runner/diagnostics.py` | Runner-side phase recording for the flight recorder |
| `worker/runner/server_job.py`, `worker/runner/_windows_job.py` | Binding engine servers to the runner's lifetime on Windows; parent watch on Windows |
| `worker/runner/audio_cpp/parent_watchdog.py` | The macOS server watchdog, shared with llama-server |
| `worker/runner/vllm/orphan_sweep.py`, `worker/runner/comfy/orphan_sweep.py` | Startup sweeps for orphaned engine servers |
| `worker/runner/rpc_donor/runner.py` | The RPC donor runner |
| `worker/runner/llm_inference/runner.py` | The MLX text runner and its lifecycle |
| `worker/runner/<engine>/` | One runner per engine; see [Built-in engines](./engines.md) |
| `worker/engines/mlx/auto_parallel.py` | Pipeline and tensor sharding, `eval_with_timeout` |
| `worker/engines/mlx/utils_mlx.py` | MLX group init, model loading, wired and cache limits |
| `download/coordinator.py` | `DownloadCoordinator`: per-node download tasks, attempts, progress, `SyncConfig`, `RestartNode` |
| `download/impl_shard_downloader.py`, `download/download_utils.py` | Fetching and locating model files |
| `utils/process_groups.py` | Stopping owned process groups without releasing the leader early |
| `utils/crash_window.py` | The edge-triggered crash circuit breaker |
| `utils/info_gatherer/` | Sampling the machine for telemetry and connectivity readings |
| `main.py` (`Node`) | Building the worker and coordinator, and replacing them on election |

## What it stores

| What | Where | Owner |
|---|---|---|
| The worker's copy of cluster state | `Worker.state`, in memory, rebuilt from events | Worker |
| Runner statuses for every node | `State.runners` | Master, from `RunnerStatusUpdated` |
| Tasks and their status | `State.tasks` | Master, from task events |
| Download outcomes (pending, completed, failed) | `State.downloads` | Master, from `NodeDownloadProgress` |
| Live download progress | Telemetry view, overlaid on `State.downloads` | Download coordinator |
| Engine-stated memory need per runner | `State.engine_package_needs` | Master, from `EnginePackageNeedStated` |
| Why an instance failed | `State.instance_failures` (newest 64) | Master, from `FailInstance` |
| Local runner supervisors | `Worker.runners`, in memory | Worker |
| Per-runner task sets, stream sequence numbers, owner routes, flight recorder | In memory on each `RunnerSupervisor` | Supervisor |
| Crash breaker history | `Worker._crash_breaker`, in memory | Worker |
| Add-on engine load outcomes | Process-wide, survives worker replacement | Worker |
| Per-model download status and attempt IDs | `DownloadCoordinator.download_status`, in memory | Coordinator |
| Model files | `SKULK_MODELS_DIR` or the node's staging directory | Coordinator; see [Model store](./model-store.md) |
| Verified input media awaiting dispatch | In memory and task-local files, bounded | Worker; see [Media](./media.md) |

## How it connects

| Kind | Name | Direction and purpose |
|---|---|---|
| Topic | `GLOBAL_EVENTS` | In: indexed events the worker applies |
| Topic | `LOCAL_EVENTS` | Out: `TaskCreated`, `TaskStatusUpdated`, `RunnerStatusUpdated`, `NodeDownloadProgress`, `TaskFailed`, `TaskDeleted`, `NodeGatheredInfo`, `EnginePackageNeedStated` |
| Topic | `COMMANDS` | Out: `FailInstance`, `RefuseInstancePlacement` |
| Topic | `DOWNLOAD_COMMANDS` | Worker out: `StartDownload`; coordinator in: start, retry, cancel, delete, purge, `SyncConfig`, `RestartNode` |
| Topic | `TELEMETRY` | Out: resources, heartbeat, live download progress |
| Topic | `DATA`, `TRACE_DATA` | Out: model output and traces to the owning API |
| Topic | `VISION_MEDIA`, `SPEECH_MEDIA`, `REALTIME_AUDIO`, `OUTPUT_MEDIA` | Media in and out; see [Media](./media.md) |
| Topic | `CONNECTION_MESSAGES` | In: authenticated sessions, recorded as topology edges |
| Events in | `AudioCppPreparationRequested`, `DemucsPreparationRequested`, `AceStepPreparationRequested`, `EnginePackageChangeRequested` | Start engine preparation or package changes addressed to this node |
| Endpoint | `GET /v1/diagnostics/node` | Includes each runner supervisor's live diagnostics |
| Endpoint | `POST /v1/diagnostics/node/runners/{runner_id}/cancel` (and the cluster form) | Cooperative cancel of one task on one runner |
| Endpoint | `POST /download/start` | Explicit retry of a failed download |

Related parts:

- [State and events](./state-and-events.md): how the worker's events are
  ordered and how a new master's snapshot reaches it.
- [Placement and memory](./placement-and-memory.md): how shards, backends,
  context limits and ring addresses are chosen, and the shared footprint
  estimator the fit guard uses.
- [Built-in engines](./engines.md) and [Add-on engines](./add-on-engines.md):
  what each runner does inside.
- [Text inference](./text-inference.md): the request path into a runner and the
  MLX generation loop.
- [Media](./media.md): input and output media, image, video and speech
  jobs.
- [Music and source separation](./music-and-separation.md): music and separation jobs.
- [Model store](./model-store.md): staging, eviction and store downloads.
- [Diagnostics](./diagnostics.md): the flight recorder and runner diagnostics.
- [Cluster membership](./cluster.md): elections and topology edges.

## Rules it keeps

- **The worker never places.** It acts on the placement in replicated state and
  reports back; refusing a placement is a request for the master to decide
  again.
- **Planning is pure.** `plan()` reads state and returns one task, so the rules
  can be tested without processes and every node with the same state plans the
  same way.
- **One runner per shard, in its own process.** A runner's crash, hang or kill
  cannot take down the node, its API or its model store.
- **Every runner acknowledges a task on admission.** The planning loop waits for
  that acknowledgement, so a runner that sat on a task would stall the node.
- **Each output stream has exactly one start and one terminal frame, from one
  publisher.** The API can then always end a stream and never sees two
  producers race.
- **Bytes never go to the master.** Output, traces and media travel on the data
  plane straight to the owning API.
- **A deterministic failure is never relaunched.** Wedges, refused models,
  incomplete files and missing engines fail the instance once, because every
  relaunch would fail again and a wedge relaunch leaks GPU memory.
- **Memory is reclaimed before it is counted again.** Teardown waits for the
  runner process to exit, even under cancellation, escalating to SIGKILL, so a
  replacement worker admits against memory that is actually free. Only a
  process stuck in the kernel can outlast that, and it is logged.
- **No engine server outlives its runner.** Death signals, watchdogs, Job
  Objects, process-group teardown and startup sweeps each cover a different way
  a server could be left behind.
- **The fit guard uses the master's estimator.** The worker and the master size
  a shard the same way; only the memory figure differs (measured now versus
  gossiped).

## Limits

- **A failed download is not retried automatically.** It needs an explicit
  retry from the dashboard or `POST /download/start`.
- **A runner that ignores cancellation keeps running.** Cancellation is
  cooperative; native or wedged work continues until the runner notices or is
  torn down.
- **The fit guard is a last resort.** It refuses on a shortfall beyond 10%, so it
  catches a node that loaded something else since placement, not small
  estimation errors.
- **A group-connect stall is reported as a wedge.** It exits through the same
  watchdog code, so the instance is recorded as `runner_wedged` even though the
  cause is the network.
- **Engines that do not queue hold the planning loop.** In-process llama.cpp,
  llama-server and vLLM read one generation past their slots and then block, so
  the worker plans nothing (including a cancel) until a slot frees.
- **A change of master restarts every runner on every node.** Serving pauses
  for about one model load. An election that re-elects the current master
  (after a peer joins, say) keeps its session, and nothing restarts.
- **Tensor parallelism needs a sharding strategy** for the model's family;
  other families can only use pipeline parallelism.
- **Knobs worth knowing:** `SKULK_WARMUP_DEADLINE_SECONDS`,
  `SKULK_GROUP_CONNECT_DEADLINE_SECONDS`, `SKULK_PIPELINE_EVAL_TIMEOUT_SECONDS`,
  `SKULK_MLX_CACHE_LIMIT_MIB`, `SKULK_FAST_SYNCH` (set by `--fast-synch` and
  `--no-fast-synch`), `SKULK_SKIP_LLM_WARMUP=1` (single-node debug only),
  `--no-worker`, `--no-downloads`. The full list is in the
  [reference](../architecture-reference.md#configuration-knobs).
