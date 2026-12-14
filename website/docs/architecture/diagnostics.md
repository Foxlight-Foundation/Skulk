---
id: diagnostics
title: Diagnostics and observability
---

<!-- Copyright 2025 Foxlight Foundation -->

This part is how an operator finds out what a Skulk cluster is doing and why
it went wrong. It is a set of read-mostly views layered from "always on and
cheap" to "deliberately switched on": a per-node health summary in `/state`,
diagnostic bundles and an always-on flight recorder for every runner,
task-scoped traces, centralized logs, observe-only performance envelopes, and
opt-in field telemetry sent to Foxlight. None of it changes how the cluster
serves work, and none of it passes through the master's ordered event log.

## How it works

```mermaid
flowchart LR
  Runner["Runner process"] -->|"phase updates<br/>(local pipe)"| Sup["Runner supervisor<br/><sub>flight recorder, 128</sub>"]
  Runner -->|"trace events<br/>(when traced)"| Sup
  Sup -->|TRACE_DATA| Owner["Owning API node<br/><sub>trace files</sub>"]
  Sup --> Diag["/v1/diagnostics/node"]
  Diag --> Fan["/v1/diagnostics/cluster<br/>and /timeline<br/><sub>fan-out over peer APIs</sub>"]
  API["API stream taps"] --> Env["Performance envelopes"]
  API --> Field["Field telemetry<br/><sub>opt-in</sub>"]
  Logs["Every process's logs"] --> Vector["Vector"] --> VL["VictoriaLogs"]
```

### Node health

The cheapest signal is the `nodeHealth` map in `GET /state`. On each request
the API derives it with `compute_node_health` in `api/node_health.py`, a pure
function over the replicated `State` and the node's telemetry view (each
node's latest readings; see [Networking](./networking.md)). Each node gets a
level (`ok`, `warn`, `error`) and a list of reasons, each with a message and a
remediation the dashboard shows on hover. The reasons are:

| Code | Meaning |
|---|---|
| `unreachable` | Every liveness signal is more than 15 seconds old; the node is about to be pruned. |
| `version_mismatch` | The node reports a different Skulk version or build from the rest of the fleet. |
| `data_transport_mismatch` | Live nodes disagree on the data transport (gossipsub or Zenoh). |
| `zenoh_isolated` | The node uses Zenoh but has no authenticated Zenoh peer while others do. |
| `download_failed` | A download terminally failed on the node. |
| `disk_low`, `disk_full` | The models volume has under 10 GB, or under 2 GB, free. |
| `gpu_serving_disabled`, `gpu_detection_degraded`, `invalid_engine_binary`, `backend_override_conflict` | Disagreements between what the node detected and what it was told (see [Node facts](./node-facts.md)). |

The derivation adds no gossip type and no command, and fixes nothing: it makes
the master's silent recoveries (routing around a node that could not download,
for example) visible.

### The flight recorder

Every runner subprocess reports where it is through a local pipe to its
supervisor in the worker, bypassing cluster state entirely
(`worker/runner/diagnostics.py`). The runner records **phases**: named steps
such as `connect_group`, `load_model`, `warmup`, `prefill_pipeline`,
`decode_stream`, `cancel_requested` and `shutdown_cleanup` (the full list is
`RunnerPhaseName` in `shared/types/diagnostics.py`). `runner_phase(...)` is a
context manager that records entering and leaving a phase, and
`record_runner_phase(...)` records one event, optionally with an MLX memory
snapshot (active, cache and peak memory, plus the wired limit). Timeouts on a
pipeline-parallel evaluation are recorded the same way, under the phase that
was running, so a post-mortem ties the timeout to its surrounding phase.

The supervisor (`worker/runner/runner_supervisor.py`) keeps:

- the **flight recorder**: the last 128 phase entries, each with its time,
  phase, event, detail, attributes, task and command IDs, and memory snapshot;
- the last 32 lifecycle **milestones** (supervisor created, process start
  requested, events received, task acknowledged, cancellation and shutdown
  requested, phase changes);
- the current phase, when it started, the last progress time, the active
  task, and the last MLX memory snapshot.

This is always on, bounded, and local: it is never gossiped. It survives a
runner wedged in native code, because the supervisor holds it, not the runner.

### Diagnostic bundles

`GET /v1/diagnostics/node` builds a `NodeDiagnostics` bundle
(`shared/types/diagnostics.py`) for the node that answers:

- **runtime**: identity, version, build, configuration;
- **resources** and the relevant **OS processes**;
- **supervisor runners**: every live runner supervisor's diagnostics,
  including its flight recorder;
- **placements**: an analysis of current instances from replicated state;
- **data plane**, **vision media egress** and **ingress**: stream lifecycle,
  ordering, queue, drop and publish metrics for model output and uploaded
  media (see [Networking](./networking.md));
- **provider**: bounded metrics for capability providers, kept in process by
  `ProviderObserver` (`api/provider_diagnostics.py`): active unary and stream
  calls against their limits, admissions and overload rejections, caller
  input queue depth, frame and inline-media byte counts, time to first output
  and lifetime, terminal outcomes and cancellations. Values are grouped only
  by the qualified capability ID; call IDs and payloads are never kept;
- **doctor**: the node's `skulk doctor` results (see
  [Node facts](./node-facts.md));
- **tailscale**: the node's own Tailscale state, best effort;
- **warnings**: top-level alerts, including mixed builds, mixed data
  transports, and leaked wired memory (more than 5 GB wired on macOS with no
  live runner, the signature of memory an abnormal Metal exit left behind,
  which only a reboot reclaims).

`GET /v1/diagnostics/cluster` fans out to every reachable peer API and returns
one entry per topology member. A peer that cannot be reached appears as an
explicit `ok: false` entry rather than vanishing. Peer bundles are read with a
tolerant decoder (`api/diagnostics_compatibility.py`) that ignores unknown
additional fields, and each entry plus the whole response carries a
`versionStatus` (`consistent`, `mixed` or `unknown`), so diagnostics still
work in the middle of a rolling upgrade. This is the one place Skulk tolerates
mixed versions; everything that affects correctness stays strict.
`GET /v1/diagnostics/cluster/{node_id}` returns one node's bundle, locally or
by proxy.

`GET /v1/diagnostics/cluster/timeline` merges every reachable node's flight
recorders into one list sorted by wall-clock time, plus a one-line synopsis
per runner (rank, phase, seconds in phase, MLX memory). It is the main tool
for distributed deadlocks: when ranks disagree about where they are, the
disagreement is visible at a glance, which no single node's view can show.

### Capture bundles and runner cancellation

`POST /v1/diagnostics/node/capture` (and `/v1/diagnostics/cluster/{node_id}/capture`
for another node) collects a heavier bundle, optionally focused on one runner
or task: the node bundle, that runner's flight recorder and latest MLX memory
snapshot, the process tree, and on macOS the output of `sample` (1 to 10
seconds, default 3), `vmmap -summary` and `footprint -p` for the runner's
process. Each sampling step is best effort; a missing tool or a timeout comes
back as a partial result with a warning. Because it only reads, it is safe to
run during an active hang.

`POST /v1/diagnostics/node/runners/{runner_id}/cancel` (and its cluster proxy)
asks one runner supervisor to cancel one live task cooperatively. It is a
debugging control: a runner stuck in native code may not notice it.

### Task-scoped traces

Tracing is off by default and is a cluster-wide switch for *new* requests.
`PUT /v1/tracing` (the toggle in the dashboard's observability panel) sends
`SetTracingEnabled` to the master, which records `TracingStateChanged`, and
every node's `State.tracing_enabled` follows. `SKULK_TRACING_ENABLED=true` on
the master sets the starting value. When the master creates a text, image,
embedding or speech task, it stamps the current value on the task
(`trace_enabled`), so turning tracing off never truncates a trace already in
progress.

```mermaid
sequenceDiagram
  participant R as Runner (each rank)
  participant S as Supervisor
  participant A as Owning API node
  R->>R: trace session collects TraceEvents
  R->>S: TracesCollected (local)
  S->>A: TRACE_DATA packet (rank, expected ranks)
  A->>A: wait for every expected rank, merge
  A->>A: write trace_<task>.json
```

A traced runner collects `TraceEvent`s in a per-task session
(`shared/tracing.py`). When the task finishes, the runner emits
`TracesCollected`, and its supervisor diverts it into one `TraceDataPacket`
per rank on the `TRACE_DATA` topic, addressed to the API node that owns the
request and listing the full set of expected ranks. Trace payloads never reach
the master or the event log. The owning API (`_apply_trace_data` in
`api/main.py`) holds at most 256 incomplete assemblies, evicting the oldest
when full, and drops any that has not completed within five minutes. Once
every expected rank has reported, it merges them and writes a Chrome-trace
JSON file to `SKULK_CACHE_HOME/traces/trace_<task_id>.json`.

`/v1/traces` lists, reads, summarizes and deletes this node's saved traces;
`/v1/traces/cluster` and `/v1/traces/cluster/{task_id}` find and proxy traces
on reachable peers. Cluster browsing is read-only: there is no central trace
store. An hourly janitor (`_prune_old_traces`, logic in
`prune_old_trace_files`) deletes trace files older than
`tracing.retention_days` in `skulk.yaml` (default 3; `0` turns pruning off).
Its first sweep runs a minute after the API starts, it rereads the setting on
every sweep, and a failure is logged and retried rather than crashing the API.

Traces are for targeted debugging: turn on, reproduce, inspect, turn off.
Centralized logging is the always-on record.

### Centralized logging

Every node writes human-readable logs to stderr and to a local file,
`SKULK_CACHE_HOME/logs/skulk.log`. The file starts fresh on each run and also
rotates at 100 MB, keeping five zstd-compressed archives
(`shared/logging.py`).

**Variable values never appear in tracebacks.** Loguru can annotate each
traceback line with the values of the variables on it, and a failing request's
frames hold that request's text or a credential being stored. Skulk turns this
off twice: `skulk/__init__.py` sets `LOGURU_DIAGNOSE=False` before any module
imports Loguru (covering command-line tools, the plugin service, spawned
interpreters and any handler Skulk does not add itself; child processes
inherit it, and an exported value is overwritten), and every sink in
`shared/logging.py` passes `diagnose=False` explicitly. Exception messages and
stack locations are still logged.

Shipping logs to a central store is opt-in: `logging.enabled` and
`logging.ingest_url` in `skulk.yaml`, editable in dashboard Settings and synced
to every node with the rest of the configuration. When enabled, a JSON sink
writes one object per log line (time, level, host name as `node_id`,
component, module, function, line, message, and exception text) in one of two
ways:

- **Internal shipper** (the default): Skulk starts `vector` as a child process
  with `deployment/logging/vector.yaml` and writes JSON to its standard input;
  Vector forwards it to the VictoriaLogs ingest URL. If `vector` is not
  installed, shipping stays off with a warning.
- **External shipper**: with `SKULK_LOGGING_EXTERNAL=1` (the macOS launchd
  installer sets it and installs a separate Vector LaunchAgent; the systemd
  installer defaults it off), Skulk writes JSON to standard output and the
  agent, configured by `deployment/logging/vector-external.yaml`, tails the
  captured file. Its lifetime is independent of Skulk's, so a Vector crash or
  slow sink cannot hold up inference.

VictoriaLogs stores the logs and Grafana searches them
(`deployment/logging/docker-compose.yml`). The sink is queued so a slow
consumer cannot block inference threads, and if Vector exits the sink removes
itself. Turning logging off in Settings removes the sink and stops Vector at
runtime. Without this configuration Skulk's logging is unchanged. Setup is in
[External logging](../external-logging.md).

### Performance envelopes

The API keeps an observe-only record of how each served model behaves as load
rises (`api/performance_envelope.py`). An **envelope** is keyed by hardware
class, model, engine and backend, and quantization. Within it, observations are
grouped by **concurrency**: how many requests the serving instance was already
handling when this one was admitted, including itself. For each concurrency
level the registry reports request, success and error counts, median and 90th
percentile time to first token, mean and median decode speed, and aggregate
decode throughput, and it estimates the **knee**: the concurrency past which
aggregate throughput stops rising. That knee is what a future admission
controller would aim for; today the data changes nothing.

One stream tap, `_tap_performance_envelope` in `api/main.py`, records one
observation per completed generation and covers every text-generation surface
(chat completions, the Claude and Responses adapters, the Ollama endpoints and
realtime turns). Cancelled streams are not recorded. The runners stamp the
truth onto their final statistics: the serving node, the resolved backend, the
in-flight count at admission, and whether the engine decodes concurrent
requests together. The served engines (llama-server, vLLM) and the in-process
MLX runner all do this, so observations are attributed to the right instance
even with replicas or several API nodes. When a runner reports nothing, the
tap falls back to its own context and this API node's outstanding-request
count, but only when exactly one instance serves the model and the serving
node's hardware is fully known; a served engine without the stamp is skipped
rather than guessed. For a serial engine aggregate throughput is not scaled by
concurrency, so the knee is not inflated.

Bounds keep the registry small: 256 samples per concurrency bucket,
concurrency above 128 folded into the top bucket, and at most 512 envelopes.
Reads go through `GET /v1/diagnostics/performance-envelopes` and the
`/cluster` fan-out, shown in the dashboard's Performance tab. Ordinary
generation responses strip all runner attribution
(`GenerationStats.redacted_for_client`); the explicit benchmark API keeps the
batching flag and admission count for black-box qualification, but node IDs
and backend tags are always removed.

### Field telemetry

Field telemetry sends anonymous performance and reliability samples to
Foxlight's benchmarks ledger. It is off until the operator says yes.
`telemetry.consent` in `skulk.yaml` is `unasked`, `enabled` or `disabled`;
only `enabled` collects, and it also needs an `install_id` and an ingest URL.
Because consent lives in the file, it survives restarts (`State` is rebuilt
each session and would forget it).

The first time someone opens the dashboard while consent is `unasked`, a
modal asks once; a browser-local marker stops it asking again, and dismissing
it leaves consent `unasked`, which collects nothing. Both switches stay in
Settings: performance telemetry and a separate `diagnostics_consent` for crash
diagnostics, which this version records but does not yet collect. Saving
consent stamps the Skulk version that obtained it, so a material change can
ask again, and generates an `install_id` (a random UUID) if there is none.

`FieldTelemetryCollector` (`api/field_telemetry.py`) runs on the API node:

- **Generation samples**, one per completed generation from a stream tap:
  model ID, engine and quantization when known, canonical hardware classes
  such as `apple-m4-24gb` (memory snapped to standard tiers, which also blurs
  identity), node count, time to first token, decode speed, token counts, and
  an error class when the generation failed.
- **Node deaths**, observed by peers: a crashed node cannot report itself, so
  the collector diffs the visible node set at each flush and records a sample
  for each node that vanished.

Samples never contain prompts, outputs, node IDs, host names, addresses or
operator strings, and the ingest service enforces the same allowlist on its
side. The queue holds 1,000 samples and drops (and counts) on overflow;
batches of up to 400 flush every 60 seconds, fail silently, and stay queued
for the next attempt. `GET /v1/telemetry/preview` shows the exact pending
batch. The install ID is the operator's private deletion key with the ingest
service, and can be rotated or cleared in Settings.
`SKULK_TELEMETRY_DISABLE=1` turns collection off on a node whatever the fleet
setting says.

### Experimental features

`SKULK_ENABLE_EXPERIMENTAL_MODE` is a node-local switch for shipping
unfinished features in a released build without exposing them
(`shared/experimental.py`, true for `1`, `true`, `yes` or `on`). The gate is
deliberately generic: it names no feature. A feature that wants gating reads
`experimental_mode_enabled()` and stays inert when it is false; if it needs an
operator toggle, it adds a field to the `experiments` section of `skulk.yaml`
and a control to the dashboard. `GET /config` reports the switch as
`effective.experimental_mode_enabled` for that purpose. An out-of-tree
capability can follow the same pattern.

No experiment is active today, so nothing reads the gate except `GET /config`,
and the dashboard shows no Experiments section. The `experiments` section of
`skulk.yaml` still parses, because the strict configuration would otherwise
refuse a file that carries it, but its three fields (`tts_streaming`,
`stt_realtime`, `speech_translation`) are ignored: those speech features are
now standard and follow the mounted model's card (see [Media](./media.md)).

### Debugging MLX hangs

When a model seems stuck in warmup, prefill or distributed generation, read the
flight recorder first (or the cluster timeline for a multi-node model). For
more detail, set on the affected nodes:

- `SKULK_MLX_HANG_DEBUG=1` to log periodic Python stack traces from a stuck
  warmup, prefill or pipeline stage, every
  `SKULK_MLX_HANG_DEBUG_INTERVAL_SECONDS` (default 30, minimum 1);
- `SKULK_PIPELINE_EVAL_TIMEOUT_SECONDS` to change the per-evaluation timeout of
  a pipeline-parallel forward pass (default 60 seconds, which is far above any
  healthy collective and still bounds a desynchronized ring). Raise it if cold
  starts trip it falsely.

`bench/repro_gemma4_hang.py` (with `bench/REPRO_GEMMA4_HANG.md`) reproduces a
known deterministic pipeline-parallel hang pattern. The operator workflow is
in [Tracing and debugging](../tracing.md).

## Where the code is

| Module | What it does |
|---|---|
| `api/node_health.py` | `compute_node_health`: the per-node health reasons in `/state`. |
| `api/main.py` | Diagnostics, trace and telemetry endpoints; peer fan-out; capture and process sampling; trace assembly and the trace janitor; the performance-envelope and telemetry stream taps; the leaked-wired-memory warning. |
| `api/diagnostics_compatibility.py` | Tolerant decoding of peer bundles and build comparison (`versionStatus`). |
| `api/provider_diagnostics.py` | `ProviderObserver`: bounded capability-provider metrics. |
| `api/performance_envelope.py` | `PerformanceEnvelopeRegistry`: bounded per-concurrency rollups and the knee estimate. |
| `api/field_telemetry.py` | `FieldTelemetryCollector`, hardware classes, consent normalization on save. |
| `shared/types/diagnostics.py` | Every diagnostics model: runner phases, flight-recorder entries, node and cluster bundles, timeline, capture. |
| `worker/runner/diagnostics.py` | Runner-side phase recording and MLX memory snapshots. |
| `worker/runner/runner_supervisor.py` | The flight recorder and milestones; `TRACE_DATA` routing of collected traces. |
| `shared/tracing.py` | Per-task trace sessions, trace markers, Chrome-trace export. |
| `routing/trace_data.py` | `TraceDataPacket`. |
| `shared/logging.py` | Console, file and JSON sinks; the Vector child process; runtime toggling. |
| `skulk/__init__.py` | Turns off Loguru's variable-value annotation for every process. |
| `shared/experimental.py` | The experimental-mode gate. |
| `worker/engines/mlx/auto_parallel.py`, `worker/engines/mlx/generator/generate.py` | Hang-debug watchdogs and the pipeline evaluation timeout. |
| `deployment/logging/` | Vector configurations and the VictoriaLogs plus Grafana stack. |

## What it stores

| What | Where | Owner |
|---|---|---|
| Flight recorder (128) and milestones (32) per runner | Worker memory | Runner supervisor |
| Provider metrics | API process memory | `ProviderObserver` |
| Performance envelopes | API process memory, bounded | `PerformanceEnvelopeRegistry` |
| Pending field-telemetry samples and the known node set | API process memory, bounded | `FieldTelemetryCollector` |
| Incomplete trace assemblies (256, five minutes) | API process memory | The owning API |
| Saved traces | `SKULK_CACHE_HOME/traces/trace_<task_id>.json` | The owning API; pruned by the janitor |
| Local log and its archives | `SKULK_CACHE_HOME/logs/` | Each process's logger |
| Vector's disk buffer (internal shipper) | `~/.skulk/vector` | Vector |
| `State.tracing_enabled` | Replicated `State` | Master, through `TracingStateChanged` |
| `logging`, `tracing`, `telemetry`, `experiments` sections | `skulk.yaml` | Settings; synced across the cluster |

Node health, bundles and timelines are computed on request and not kept.

## How it connects

- **Topics:** `TRACE_DATA` (runner supervisor to owning API). Health reads the
  telemetry view fed by `TELEMETRY`. See [Networking](./networking.md).
- **Commands and events:** `SetTracingEnabled`, `TracingStateChanged`;
  `TracesCollected` stays inside the worker and is diverted, never indexed.
  See [State and events](./state-and-events.md).
- **Endpoints:** `/state` (`nodeHealth`), `/v1/diagnostics/*`,
  `/v1/tracing`, `/v1/traces*`, `/v1/telemetry/preview`, `PUT /config` for the
  logging, tracing and telemetry settings, and `GET /events` for the API-side
  event log. Full list in the [API guide](../api-guide.md) and the
  [reference](../architecture-reference.md#diagnostic-mechanisms).
- **Other parts:** runner phases come from
  [Workers and runners](./workers-and-runners.md) and the
  [engines](./engines.md); `doctor` results from [Node facts](./node-facts.md);
  the telemetry-plane metrics at `GET /v1/diagnostics/telemetry` and the data
  plane metrics belong to [Networking](./networking.md); the
  [dashboard](./dashboard.md) presents all of it in the observability panel
  (Live, Node, Traces and Performance tabs) and Settings.

## Rules it keeps

- **Diagnostics never enter the event log or `State`.** Flight recorders,
  traces, envelopes and telemetry would flood the ordered log and the master;
  the only replicated piece is the one tracing flag.
- **Everything kept in memory is bounded.** A long-lived node must not grow
  its diagnostics without limit, so every buffer, queue and map has a cap and
  an eviction rule.
- **Observation never breaks serving.** Every stream tap is guarded; a failure
  in recording drops the observation, not the response.
- **Unreachable peers are reported, not hidden.** A missing entry would look
  like a healthy cluster.
- **Peer diagnostics are tolerant; everything else is strict.** Diagnostics
  must keep working during a rolling upgrade, but this tolerance never extends
  to correctness-bearing messages.
- **Logs never contain variable values from tracebacks.** A failing frame can
  hold a prompt or a credential.
- **Field telemetry collects nothing without explicit consent, and nothing
  identifying with it.** The allowlist is enforced on both ends, and a node
  kill switch overrides the fleet.
- **Performance envelopes skip rather than guess.** A misattributed sample
  would corrupt the knee for every later reader.
- **Turning tracing off never cuts a trace short.** The flag is stamped on the
  task when it is created.

## Limits

- **Diagnostics are not authoritative.** Health reasons and bundles are views
  of the moment; telemetry can be late, so a reason may lag reality by a few
  seconds.
- **Fan-out uses the default port.** Cluster diagnostics, traces and envelopes
  reach peers at port 52415 on addresses found by probing; a peer API on
  another port, or with no API, appears as unreachable.
- **Process sampling is macOS-only.** Elsewhere a capture returns a single
  failed sample saying so.
- **Runner cancellation is cooperative.** It may not stop a runner wedged in
  native code.
- **A trace is lost if any rank never reports** within five minutes, or if a
  runner has no owner route for it.
- **Performance envelopes are per API node and in memory.** They reset on
  restart, and with several API nodes each one holds only the requests it
  took.
- **Log shipping needs Vector installed** (or an external agent) and a
  reachable VictoriaLogs.
- **Knobs:** `tracing.retention_days`, `logging.enabled`,
  `logging.ingest_url`, `telemetry.*`, `SKULK_TRACING_ENABLED`,
  `SKULK_LOGGING_EXTERNAL`, `SKULK_TELEMETRY_DISABLE`,
  `SKULK_ENABLE_EXPERIMENTAL_MODE`, `SKULK_MLX_HANG_DEBUG`,
  `SKULK_MLX_HANG_DEBUG_INTERVAL_SECONDS`, `SKULK_PIPELINE_EVAL_TIMEOUT_SECONDS`.
  See the [reference](../architecture-reference.md#environment-variables).
