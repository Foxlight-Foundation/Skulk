---
id: steward
title: The steward
---

<!-- Copyright 2025 Foxlight Foundation -->

The **steward** is a model that Skulk keeps running on the cluster so an
operator can ask the cluster about itself in plain language: what is running,
why something failed, whether a model would fit. It answers by reading the
cluster's own state through a fixed set of read-only tools, and it can suggest
a small set of actions (place, stop or restart a model, cancel a download) that
do nothing until a person approves them. Operators see it as "Skulk"; the word
steward survives only in internal names (`system_role: "steward"`, the
`skulk/steward` model id, `/v1/steward`). Setup and day-to-day use are in the
user guide, [Talk to Skulk](../steward.md); this page explains how it works.

## How it works

The feature is called **intelligent-fabric mode**. It is off by default and is
switched on with the `intelligent_fabric` section of the cluster settings
file, `skulk.yaml` (dashboard: Settings, Intelligent Fabric). Like every
cluster setting, it reaches every node through the ordinary settings sync, and
both the master and the API re-read it from disk each time they need it, so a
change made on any node takes effect within one planning pass.

```mermaid
flowchart LR
  Op["Operator<br/><sub>dashboard or any<br/>OpenAI client</sub>"] -->|"model: skulk/steward"| API["API node<br/><sub>StewardHarness</sub>"]
  API -->|"read tools"| Views["State, telemetry,<br/>diagnostics, docs"]
  API -->|"TextGeneration pinned<br/>to the steward instance"| Runner["Steward instance<br/><sub>an ordinary model<br/>with system_role</sub>"]
  API -->|"ProposeStewardAction"| Master["Master<br/><sub>keeps exactly one steward,<br/>orders proposals</sub>"]
  Person["Approving operator"] -->|"DecideStewardAction"| Master
  Master -->|"existing typed commands"| Cluster["Place, delete,<br/>cancel download"]
```

### Keeping exactly one steward

The steward is an ordinary model instance with one extra field:
`BaseInstance.system_role = "steward"`. The master treats "exactly one
instance with that role exists" as an invariant of its planning loop
(`Master._maintain_steward_placement`, run every planning pass, about every
ten seconds, once a newly started master's topology has settled). On each pass:

- **Mode off:** any steward instance is torn down (failing its in-flight tasks
  first, cancelling downloads nothing else needs, then deleting it), so a
  disabled steward never keeps holding memory while hidden.
- **More than one steward:** possible for a moment around a master failover.
  The master keeps the one with the lowest instance ID and tears down the rest.
- **One steward:** nothing to place; the pass checks for a better brain
  instead (next section).
- **No steward:** the master walks the preference list `steward_models` and
  places the first card it can. Attempts are paced to one a minute, so an
  unplaceable steward logs a warning and retries calmly.

The default preference list (`IntelligentFabricConfig` in `store/config.py`)
runs from the best brain to a floor every fleet can host:

| Order | Card | Why it is there |
|---|---|---|
| 1 | `unsloth/Qwen3.6-35B-A3B-GGUF` | The 35B brain. The GGUF card is text-only, so it is eligible on the served lanes as well as the in-process ones, and so on more kinds of node than its MLX sibling. |
| 2 | `mlx-community/Qwen3.6-35B-A3B-4bit` | The same brain for Apple-only fleets, which have no GGUF engine. |
| 3 | `Qwen/Qwen3.6-35B-A3B-FP8` | The same brain on vLLM (CUDA or ROCm). |
| 4, 5 | `mlx-community/Qwen3.5-4B-MLX-4bit`, `unsloth/Qwen3.5-4B-GGUF` | The small-fleet tier. |
| 6 | `unsloth/Qwen3.5-0.8B-GGUF` | The floor, so a CPU-only fleet can still place a steward. |

An operator may replace the list in `skulk.yaml` with any catalog text model
that supports tool calling; the dashboard toggles the mode but does not edit
the list. Every candidate goes through `_place_steward_model`, which skips
(warning once per card) a card that `steward_candidate_is_servable` rejects:
the card must declare text generation, must not be routed to a non-text runner
(speech or another specialized task), and its resolved capability profile must
support tool calling. A card missing from the catalog is skipped too. The
placement itself is an ordinary `PlaceInstance` with `min_nodes=1`, pipeline
sharding, the ring topology, and `system_role="steward"`, run through the same
planner and memory admission as any model (see
[Placement and memory](./placement-and-memory.md)). One difference: the
planner removes engine packages from the candidates for any placement with a
system role (`without_engine_packages` in `master/placement.py`), because the
steward always runs with tools and an engine package's chat dialect has none.

Losing the steward needs no special handling. If its node dies, the liveness
pass tears the instance down like any other, and the next planning pass places
a new one. A newly elected master runs the same pass, so the steward comes back
after failover without any dedicated failover code. The repair builders that
re-place a refused or failed instance copy `system_role` from the old instance,
so a repaired steward is still the steward.

The steward is protected from ordinary operator surfaces:

- `DELETE /instance/{instance_id}` answers 409 for the steward while the mode
  is on (the master would only re-place it). Internal teardown paths send
  `DeleteInstance` directly and are unaffected.
- `POST /instance` refuses any caller-supplied instance with a `system_role`
  (400), so nothing can impersonate the steward. Only the master's invariant
  pass and the repair builders set the role.
- The dashboard hides instances with a `systemRole` from every instance list.
- Restart recovery leaves the steward out of its record, and a machine
  returning after a restart does not bring the steward back with it: the
  invariant handles the steward on its own (see
  [Restart recovery](./restart-recovery.md)).

The underlying card stays an ordinary model. A request naming the card's own
model ID (rather than `skulk/steward`) is a plain chat request with no tools
and no cluster access. When ranking instances for such a request
(`text_generation_instances`) the master puts the steward instance behind any
ready ordinary instance of the card, but if none is ready the request can run
on the steward instance.

### Moving up to a better brain

When a steward is running and a card earlier in the list becomes placeable,
`_maintain_steward_upgrade` converges upward without ever running two
stewards at once:

1. **Check the candidate fits.** The master dry-runs each higher-preference
   card against a memory snapshot in which only the current steward's memory
   is handed back (`_steward_replacement_memory_inputs`). The snapshot is used
   only for this decision; the real placement later uses observed memory.
2. **Wait for stability.** The same candidate must stay placeable for five
   minutes (`STEWARD_UPGRADE_STABILITY_SECONDS`). Any change resets the clock.
3. **Prestage.** The master sends `StartDownload` for every shard the
   candidate's placement would need that is not already downloaded. The current
   steward keeps serving meanwhile.
4. **Wait for idle.** Once every shard is downloaded, the current steward must
   be idle (every runner Ready, no pending or running task) for 30 seconds
   (`STEWARD_UPGRADE_IDLE_SECONDS`).
5. **Swap.** The master tears the current steward down. On the next pass the
   ordinary invariant walks the list from the top (skipping its one-minute
   pacing, since the successor is staged) and places the best card that fits,
   normally the staged one. If that card no longer fits, the walk simply falls
   through to the next card.

A swap starts a 30-minute cooldown (`STEWARD_UPGRADE_RETRY_COOLDOWN_SECONDS`)
before the master considers another upgrade, so a brain that fails to come up
cannot cause a replace loop.

### The `skulk/steward` model

Operators talk to the steward through the ordinary
`POST /v1/chat/completions` endpoint with the reserved model ID
`skulk/steward` (`STEWARD_VIRTUAL_MODEL_ID`). The API checks for that ID
before resolving any model card, so no Hugging Face repository of the same name
can shadow it. Streaming and non-streaming both work, so any OpenAI-compatible
client can use the steward with no special integration. While the mode is on,
`GET /v1/models` lists the ID as a flagged entry named "Skulk" (tags `system`
and `steward`, `system_role: "steward"`).

`API._steward_chat_completions` refuses a request before the response starts,
in this order:

1. **400** for document attachments.
2. **400** for client `tools`: the steward's tools belong to the server.
3. **400** for a `tool_choice` that forces a function, which could never be
   honored.
4. **404** when intelligent-fabric mode is off.
5. **400** when the conversation does not end with a user message.
6. **503** when no steward is ready, with the status payload described under
   [Status and the canary](#status-and-the-canary), a human-readable `message`,
   and `Retry-After: 15`. This lets a client tell "the fabric is still setting
   up" apart from "the answer failed halfway". The in-stream error remains
   only for the race where the placement disappears after this check.

The API keeps only user and assistant messages (flattening multimodal parts to
their text) and drops any client system message: the steward always runs with
its own system prompt. That prompt tells the model it *is* Skulk, speaking in
the first person as the distributed fabric, and sets the evidence rules the
next sections describe.

Installed chat middleware (see [Extensions](./extensions.md)) still sees the
steward's turn. `_steward_extension_transform` presents it in the same shape as
an ordinary request: the steward prompt as `instructions` and the operator
history as `input`. Only those two fields are read back; the steward's sampling,
tools and model cannot be changed by middleware. If a transform leaves the turn
without a trailing user message, the whole transform is discarded. The
middleware's response tap is applied once to the whole turn, not to each
investigation step, and never to the canary.

**Proposal authority comes from the request.** Proposal tools are offered only
when the HTTP request passes the ordinary operator mutation check
(`_operator_mutation_allowed`: loopback, a direct trusted-fabric peer, or the
authenticated operator gateway). Without it the steward still answers, with
read-only tools. A separate `plugins:read` grant adds the
installed-capabilities tool, and the API rechecks that grant before every read.

### One steward turn

`StewardHarness.run_turn_chunks` runs one turn. The harness is built fresh for
each request and holds nothing between turns: the client carries the history,
and the steward instance is looked up in replicated state each time, so a
master failover or a re-placement is invisible to the caller.

```mermaid
flowchart TB
  Start["Operator question"] --> Base["Fetch get_cluster_state<br/><sub>always, before any generation</sub>"]
  Base -->|"missing or invalid"| Err["Error: could not read state,<br/>no answer generated"]
  Base --> Inv{"Standalone version or<br/>capability question?"}
  Inv -->|yes| Fixed1["Fixed answer from<br/>one inventory tool"]
  Inv -->|no| Fact{"Standalone node-count or<br/>download-status question?"}
  Fact -->|yes| Fixed2["Fixed answer from<br/>observation counts"]
  Fact -->|no| Loop["Investigation loop<br/><sub>up to 8 steps, one tool per step</sub>"]
  Loop --> Answer["Answer"]
```

**The baseline is mandatory.** Before any generation, after the history and
any middleware changes are in place, the harness itself calls
`get_cluster_state` and inserts the call and its result into the conversation
as if the model had made it. The model cannot skip it, on a follow-up or a
greeting or anything else. If the result is missing, is an error, or lacks a
valid node count and node list, the turn ends with an error and no generated
text at all, not even a streamed prefix. This guarantees the model has current
evidence; it does not guarantee it reads that evidence correctly.

**Some questions get a fixed answer.** Before involving the model, the harness
matches the latest question against two small vocabularies, and only a full
match counts, so a compound or action request is never swallowed:

- `inventory_question` (`api/steward_inventory.py`) recognizes standalone
  version questions ("what version are you running?") and capability
  questions ("which capabilities are available?"). The harness calls
  `get_cluster_versions`, `get_capability_nodes` or, for "installed" with the
  read grant, `get_installed_capabilities`, and renders the result directly.
- `factual_question` (`api/steward_observations.py`) recognizes standalone
  node-count and download-status questions ("how many nodes do you currently
  have?", "are there any downloads in flight?"), with optional greetings and
  "please". The answer is rendered from `StewardObservations`, counts taken
  from the full state snapshot before any compaction.

Those observation counts are careful about what they claim. The node count is
the number of topology transport peers, not physical hosts, capability nodes or
cloud pods. Downloads are node-staging records split into queued (pending),
transferring (ongoing), and retained completed and failed history; model-store
fetches are a separate inventory. The snapshot carries the API's read time,
which is not telemetry freshness, and per-transfer timestamps are not
available, so the answer never claims bytes are moving right now. A missing or
malformed section yields an unknown (null) count, never zero, and the answer
says it could not determine the figure.

**Otherwise the model investigates.** `_run_investigation` gives the model up
to eight steps (`MAX_STEPS_PER_TURN`). Each step is one generation pinned to
the steward instance (`TextGeneration.target_instance_id`) through the
ordinary text dispatch path, so the card's own prompt rendering and tool-call
parsing apply (see [Text inference](./text-inference.md)). Each generation
uses temperature 0.1, a 1,024-token limit and thinking switched off
(`STEWARD_THINKING_ENABLED = False`): candidate models were benchmarked with
and without thinking, thinking made the finalists measurably less trustworthy
on this workload while gaining nothing, so the harness pins it off for every
brain rather than recording the verdict on one card. Within a step:

- The harness runs only the first tool call. If the engine returned no
  structured call, it parses `<tool_call>` or `<function=...>` markup from the
  text (`parse_text_tool_calls`).
- Tool failures go back to the model as a JSON error, so it can recover from
  its own bad call. Nothing is raised to the client.
- On the last step the harness adds a user message telling the model to answer
  now. If no answer comes, the turn ends with a fixed "ran out of
  investigation budget" reply.

**What the client sees.** Each tool call streams as a line of thinking text,
which the chat adapters turn into `reasoning_content`, followed by the answer
as ordinary content. The answer streams live behind a hold-back gate
(`splittable_prefix`): text that could be the start of tool-call markup is held
until it is clear, and markup is never emitted as content. If a step held text
back but no tool call parsed, the held text is released only when the step
contains real prose, so a literal example of markup inside an answer survives
while a malformed bare tool attempt does not leak. Usage is summed across the
turn's steps and reported on the final chunk.

**Cancelling a turn.** The response advertises one command ID for the whole
turn, while each step runs under an inner ID the client never sees.
`API._steward_turns` maps the outer ID to the turn's harness from before the
response starts until its outermost iterator ends. `POST /v1/cancel/{command_id}`
with the outer ID calls `StewardHarness.cancel_turn`, which cancels the step
in flight and latches the turn shut, so no further step or tool call runs (a
cancel that lands while a step is being dispatched cancels the new inner
command). A client that disconnects mid-step also cancels the inner
generation, so the runner does not keep generating for nobody. A cancelled
turn ends without a final chunk, as any cancelled generation does.

### What the steward can read

All observation tools are read-only views over APIs the node already serves
(`StewardHarness._execute`). Every result is capped at 6,000 characters
(`MAX_TOOL_RESULT_CHARS`) and is always valid JSON. Node IDs are replaced with
friendly node names, and the prompt forbids the model from showing internal
node, instance, runner, task or command identifiers to an operator.

| Tool | What it returns |
|---|---|
| `get_cluster_state` | The operator summary of `/state` (below). Also the mandatory baseline. |
| `get_node_resources` | Each node's (or one named node's) backends, data transport, Zenoh peer count and capability conflicts. |
| `get_telemetry_diagnostics` | The local telemetry pipeline counters: publishes, drops, no-peer publishes. |
| `get_data_plane_diagnostics` | Model-output stream counts, ordering gaps, queue pressure, drops, publish failures. |
| `get_node_diagnostics` | One named node's complete diagnostic bundle, fetched from that node. |
| `get_cluster_versions` | Each node's actual Skulk version and commit, coverage, and `releaseCurrency: "not checked"`. Matching builds do not mean the latest release. |
| `get_capability_nodes` | Current capability-node advertisements from `/state.capabilityNodes`: name, host, bundle, version, status, owner availability. Not inference backends, not an installation inventory, and no execution authority. An empty list does not prove nothing is installed. |
| `get_installed_capabilities` | Only with the `plugins:read` grant: managed installations on this API host (including disabled ones), or one exact operation contract. Other hosts are out of scope. |
| `get_performance_envelopes` | Observed latency and throughput by hardware, model, engine and concurrency. |
| `run_doctor` | One named node's `skulk doctor` results. |
| `search_docs` | Up to four matching sections of Skulk's own documentation. |
| `get_model_catalog` | The first 40 catalog entries with context length, family, quantization, tags and capabilities. |
| `assess_inference` | A trimmed workload assessment (see [Workload assessment](#workload-assessment)). |

**The cluster-state summary** (`steward_operator_summary`) is built so the
model can copy facts rather than reconstruct them from prose. It holds the
exact node count; per-node identity, memory, accelerator, backends, hardware
classes and participation; and a `supports` table for CUDA, ROCm and MLX
worked out from advertised backend tags only, never from the hardware vendor,
and null when a node has advertised no backends. Instances are split into
non-overlapping lifecycle buckets derived from runner statuses:
`operatorActivePlacements` (placing, loading, warming),
`operatorReadyOrRunningInstances`, and `operatorStoppingOrFailedInstances`.
"Placing" therefore never includes a model that is already ready. Retained
instance failures appear separately as `historicalTerminalFailures`, each
marked historical and not current, so a vanished failed placement cannot be
reported as live. Downloads are listed per node with explicit active,
transferring and historical flags.

Internal services are kept out of routine answers. The steward's own instance
(`fabricSystemInstances`) and failures of system-role instances are removed
from the summary unless the question explicitly asks about the steward,
internal services, the resident model or "your brain"
(`internal_service_question`). The steward is therefore never counted as an
operator-placed model.

When the full summary exceeds the size cap, `steward_operator_tool_result`
compacts it: every lifecycle bucket gets space first, then nodes, then active
downloads before finished ones, then historical failures, then disk readings.
A `coverage` table records how many rows of each kind were included out of the
total, and the observation counts are always included whole, so exact counts
survive compaction.

**Documentation search** (`api/steward_docs.py`) is a small tf-idf index built
on first use from the running checkout's own docs: every top-level
`website/docs/*.md` page plus the README, with the architecture reference and
API guide indexed first. It needs no embedding model, so it works on a cluster
with nothing else running, and it always describes the release that is
running. An installation without the docs directory (a wheel install) reports
that the docs are unavailable instead of returning an empty result.

### Proposals and approval

The steward never holds authority to change the cluster. It can only create a
**proposal**: an inert, expiring request recording the exact typed action, the
steward's rationale (up to 1,024 characters), one to eight pieces of evidence
(up to 512 characters each), the expected effect, and a ten-minute expiry
(`STEWARD_PROPOSAL_LIFETIME`). A separately authorized person approves or
rejects it.

The four proposal tools resolve their target to exact identities before
proposing:

| Tool | Action recorded | How the target is chosen |
|---|---|---|
| `propose_place_model` | `StewardPlaceModelAction`: the full authorized model card, pipeline sharding, ring topology, `min_nodes` | A placement preview must succeed first, and the card must load from the authorized catalog. |
| `propose_stop_model` | `StewardStopInstanceAction`: the complete reviewed instance | The one ordinary (non-system) instance serving the model; two or more is refused as ambiguous. |
| `propose_restart_model` | `StewardRestartInstanceAction`: the complete reviewed instance | Same as stop. |
| `propose_cancel_download` | `StewardCancelDownloadAction`: node, friendly node name, model, and the exact download attempt ID | The live (pending or ongoing) attempt for that model on the named node. |

The API sends the proposal to the master as `ProposeStewardAction` (refused if
the mode is off). The master accepts it only if it is new and pending, not
already expired, not dated more than 30 seconds in the future, lives at most 15
minutes, and fewer than 32 proposals are pending. A redelivered proposal ID is
ignored. Accepted proposals are recorded with the `StewardActionProposalChanged`
event, which the API reads back from `State.steward_action_proposals`.

```mermaid
stateDiagram-v2
  [*] --> pending
  pending --> rejected: operator rejects
  pending --> expired: deadline passes
  pending --> stale: reviewed target changed
  pending --> approved: approve (restart, cancel download)
  pending --> dispatched: approve (place, stop)
  pending --> failed: approval refused
  approved --> dispatched: effect armed or replacement placed
  approved --> failed: refused or timed out
  dispatched --> failed: recovery refused
```

**Deciding.** An operator lists proposals with `GET /v1/steward/proposals`
and decides one with `POST /v1/steward/proposals/{proposal_id}/decision`
(`{"approved": true|false}`). Both require operator mutation authority. The
list is a safe projection (`steward_action_proposal_view`) with internal node,
instance, command and model-card payloads removed, newest first. Deciding a
proposal this node does not know is a 404; deciding one that has already left
pending is a 409 carrying its status and outcome. Otherwise the API sends
`DecideStewardAction`, recording who decided as `authenticated_operator_gateway`
or `trusted_fabric_operator`, and returns at once; the client polls the list
for the result.

The master orders each decision exactly once. Rejection records `rejected`. An
approval that arrives after expiry records `expired`. With the kill switch set
it records `failed`. Otherwise `_execute_approved_steward_action` revalidates
the reviewed target against current truth (the same checks as the staleness
pass below) and translates the action into the existing typed command paths.
A refusal records `failed` with the reason as the outcome. What happens next
depends on the action:

- **Place.** The master checks the card is unchanged, then runs the ordinary
  planner against current instances plus any placements it has already
  reserved for other approved proposals, so back-to-back approvals cannot both
  claim the same memory before State reflects the first. It emits the
  placement events with the decision and records `dispatched`. The new
  instance's ID is the command ID, which is what makes recovery after failover
  exact.
- **Stop.** The approval records `dispatched` but emits nothing yet. Once the
  decision is in replicated State, the next planning pass
  (`_reconcile_dispatched_steward_actions`) checks the live instance is still
  exactly the reviewed one and is not a system placement, then deletes it and
  cancels downloads nothing else needs. If the instance is already gone, the
  stop is complete.
- **Restart** is two-phase. The approval checks the reviewed card is still the
  catalog's card and records `approved`, which durably arms the teardown. Once
  that is in replicated State, `_resume_approved_steward_restarts` deletes the
  exact reviewed instance once. After the deletion has applied, it places the
  captured intent again (the same replacement command repairs use) against
  observed memory plus reservations, retrying while the old runner's memory is
  still being released, and records `dispatched`. If capacity has not appeared
  five minutes after the decision, the restart is `failed`.
- **Cancel download.** The approval checks the reviewed attempt is still active
  and records `approved`. Once that is in replicated State,
  `_arm_approved_steward_download_cancellations` records `dispatched`. Once
  that too is in replicated State, the reconcile pass sends `CancelDownload`
  with the exact attempt ID on `DOWNLOAD_COMMANDS`. The download coordinator on
  the node cancels only that attempt; if a newer attempt has replaced it, the
  master records `failed` instead. The cancellation is forwarded only after
  both the approval and the armed dispatch are durable, so a failover can
  neither lose nor repeat it.

`dispatched` means the command was accepted, not that the model finished
loading or the download finished stopping. Stop and restart proposals capture
the complete reviewed instance, so an approval refuses a different instance
that has taken the same ID, and refuses a target that another approved stop or
restart already owns.

**Staleness and expiry.** Every planning pass, the master first orders
`expired` (decided by `fabric_expiry`) for every pending proposal past its
deadline, then rechecks every other pending proposal with the approval checks
in `master/steward_staleness.py`, pure functions shared with the approval path.
When the reviewed target has changed, it orders the terminal status `stale`
(decided by `fabric_staleness`) with an outcome naming the change, for
example "The instance changed after review: it now runs on A, B instead of
C." The checks are:

- Stop and restart: the instance no longer exists or was replaced; it became a
  system placement; it serves another model; its nodes, runners, card, layer
  split, context window or exclusions changed (`describe_instance_drift`);
  another approved action owns it. A restart is also stale if its card left
  the catalog or changed.
- Place: the card left the catalog or changed. Capacity is deliberately not a
  staleness reason, because approval recomputes the placement anyway.
- Cancel download: a newer attempt replaced the reviewed one, or the reviewed
  attempt itself completed or failed. An attempt that is merely not seen is
  *not* marked stale by the background pass, because a master change clears
  live download telemetry until nodes report again; approval, which treats
  absence as evidence, refuses it instead.

A stale proposal stays stale: if the action is still wanted, the steward
proposes it again against current state. Approval refusals use the same
wording, so an operator reads the same reason either way.

**Failover.** Proposals live in replicated State, and a newly elected master
carries them into its session and seeds its own ordered copy from them. Its
memory of which effects it has already issued starts empty, so for five
minutes after a proposal's dispatch time the reconcile pass checks replicated
State for that proposal's exact effect (the placed instance ID, the deleted
instance, the replacement instance ID, the live download attempt) and issues a
missing effect once. This closes the window where the old master ordered the
decision but died before its action events landed. A whole-cluster restart is
different: restart recovery restores the proposal audit with every open
proposal made terminal (pending becomes expired, approved or dispatched becomes
failed), so nothing restored can cause an action.

**Bounds.** At most 32 pending proposals. The retained audit targets 128
records, both in the master and in `apply()`; pending and approved proposals,
and dispatched ones inside their five-minute recovery window, are never pruned,
even if that briefly exceeds the target.

**The kill switch.** `SKULK_FABRIC_CAPABILITIES_DISABLE=1` in the master's
environment fails every approval, every armed cancellation, every restart
waiting to complete, and every carried dispatch recovery, closed. Set on an
API node, the same variable withholds extension proposal tools there (see
below). There is
no autonomous approval and no per-action grant policy: every action needs a
person's decision.

### Status and the canary

`GET /v1/steward` (`StewardStatusResponse`) tells a client whether to offer the
steward and what to show while it is not ready. The chat preflight uses the
same function (`API._steward_status`), so the two can never disagree.

| Field | Meaning |
|---|---|
| `enabled` | Intelligent-fabric mode is on. |
| `present` | A steward instance exists in State. |
| `ready` | Every runner of that instance is Ready or Running. |
| `steward_model`, `instance_id` | What is serving, when present. |
| `desired_model` | The better brain being prestaged, or the serving brain. |
| `transition` | `idle`, `prestaging` (a higher-preference card has a live download) or `repairing` (mode on, no steward). |
| `progress` | Downloaded fraction of the prestaging brain, when measurable. |
| `state` | One word for display, from `derive_steward_state`. |

`state` is `disabled` when the mode is off; `ready` when serving with a clean
canary record; `degraded` when serving but the canary has at least one
outstanding failure; `downloading` when placed and the model still has a live
download record; and `starting` otherwise (not yet placed, or placed and
loading). The booleans stay authoritative; `state` is only the summary.

**The canary** (`API._steward_canary_loop`) catches a steward that looks alive
in State but is stuck in generation. Every 300 seconds, one API node probes it.
`canary_probe_target` picks the prober as the node with the lowest node ID
among nodes advertising `NodeResources.api_available` (plus itself), so a
worker started with `--no-api` can host the steward without being chosen to
probe it. It probes only when every steward runner is Ready (not Running) and
no task for the instance is pending or running: a steward that is busy and
stuck belongs to the worker's own stall detection. The probe is a minimal
generation pinned to the instance ("Reply with the single word OK.",
temperature 0, eight tokens, thinking off, no middleware tap). It passes only
if non-thinking text arrives and the generation finishes within 120 seconds;
an expired deadline fails it even after some text, because partial output
followed by a stall is exactly the fault it exists to catch. No model judges
another model's health.

Failures are counted per instance in `StewardCanaryState`, shared with the
status endpoint, so the first failure already shows as `degraded`. A skipped
probe is not evidence of health and does not reset the count; a success or the
instance disappearing does. After three consecutive failures
(`CANARY_FAILURE_THRESHOLD`) the API sends `FailInstance` with error code
`runner_unresponsive`, which records the failure and tears the instance down;
the master's invariant places a new steward on the next pass.

### Workload assessment

`GET /models/assessment` answers "would this exact model, at this context and
concurrency, fit on the cluster, and if not, what would it need?" without
placing or reserving anything. The dashboard's model selection
(`components/models/InferenceAssessmentPanel.tsx`) renders it, and the steward
reaches it through `assess_inference`. Parameters are `model_id` (an exact
catalog alias; no Hugging Face discovery), `context_tokens` (input plus output
per request, 256 to 1,048,576, default 8,192), `concurrent_requests` (1 to 16,
default 1) and repeatable `excluded_node_ids`.

`assess_inference` (`master/inference_assessment.py`, a pure function the API
calls; contracts in `shared/models/inference_assessment.py`) works like this:

1. **Blockers first.** A text-only assessment: a card without text generation,
   a context above the card's limit, or incomplete artifact components with no
   legacy compatibility is `blocked`. A card without an immutable revision,
   a positive weight size, or cache geometry is `insufficient_evidence`.
2. **Discount stale evidence.** Nodes whose memory reading is older than 60
   seconds, whose resource advertisement is older than 120 seconds, or (for GPU
   nodes) whose system reading is older than 60 seconds are left out. These are
   local receipt times; a heartbeat cannot refresh a stale memory reading.
3. **Reserve what is committed.** System RAM and GPU memory are reserved for
   existing instances the same way master admission does.
4. **Count what already serves.** Idle Ready ordinary instances of the same
   authorized card take requests first, up to their slots and context window.
5. **Plan new replicas** through the production planner (`place_instance`),
   trying pipeline then tensor sharding and both ring topologies, largest
   request group first. Observed llama-server slots share one context pool, so
   several requests can fit in one replica; other engines are counted as
   serial replicas, one request each. Each planned replica's estimated
   footprint is debited before the next is planned.
6. **Size external hosts.** For each engine with evidence (the card's
   compatible backends, plus signed engine-support claims that name a concrete
   lane), it builds one hypothetical full-model host just large enough and
   checks it with the same planner. These are specifications, never offers:
   `offer_available` is always false and no price or stock is read. vLLM and
   engine-family claims with no concrete compute are left out and noted.

The result is `local`, `external_required`, `blocked` or
`insufficient_evidence`, with reasons, the assumptions above, and explicit
uncertainty. `readiness` is `loaded_not_workload_verified` only when every
replica is an existing instance; otherwise `not_observed`. An estimate is not
proof the model loads or serves at any speed, external configurations host the
whole workload (no mixing of local and remote memory), and `provisioning` is
always `recommendation_only`. The steward's tool trims the result to three
reasons, three replicas and three external configurations, and points to the
endpoint for the rest. The dashboard's "Burst" chip in model discovery is
separate and only advisory.

### Extension steward tools

A trusted installed extension may add tools through the optional
`StewardToolProvider` facet (`extensions/steward.py`). Each tool is named
`extension_<name>`, so it cannot shadow a built-in tool, and is either `read`
or `proposal`. Discovery runs per model step with a two-second deadline, at
most 16 tools per extension and 32 in all, and a name claimed by two extensions
is dropped. Proposal tools appear only when the request has mutation authority
and `steward_actions_allowed()` holds (mode on and no kill switch). Before each
call the harness rechecks that the exact tool contract (by revision hash) is
still offered and validates the arguments; reads have five seconds and
proposals twenty. Extensions receive no approval credential: any effect stays
behind the extension's own approval. Details are on
[Extensions and capabilities](./extensions.md).

### Dashboard

The dashboard (see [Dashboard](./dashboard.md)) presents the steward as
"Skulk":

- The header shows the steward link only while the mode is on (it polls
  `GET /v1/steward` every 30 seconds). Settings has an Intelligent Fabric
  toggle; it does not edit the preference list.
- One app-wide `StewardControllerProvider`
  (`components/pages/StewardChatView.tsx`) owns the conversation and its
  requests, so switching between the page and the drawer presentation does not
  reset drafts, abort a stream or duplicate a decision. Steward messages are
  kept in the ordinary browser chat history under the `skulk/steward` model;
  drafts are per conversation and not saved. Switching to or deleting another
  conversation cancels the running request.
- Proposal cards poll the safe proposal list and offer separate Approve and
  Reject buttons. A settled proposal stays on screen for ten minutes with its
  status and reason (`components/steward/proposalVisibility.ts`); the IDs a
  viewer dismissed are kept in that browser only.
- When a ready streaming speech model offers the bundled `skulk` voice, the
  dashboard can speak answers sentence by sentence with that voice pinned on
  every request. It never substitutes another voice for the fabric.

## Where the code is

Paths are under `src/skulk/` unless noted.

| Module | What it does |
|---|---|
| `api/steward.py` | The harness: tool definitions, system prompt, the turn loop, tool execution, the cluster-state summary and compaction, proposal views, status model, canary target selection and probe. |
| `api/steward_observations.py` | `StewardObservations` counts and the fixed node-count and download answers. |
| `api/steward_inventory.py` | Version and capability-node inventories and their fixed answers; detection of questions about internal services. |
| `api/steward_docs.py` | The documentation index behind `search_docs`. |
| `api/main.py` | `_steward_chat_completions`, `_steward_extension_transform`, `_steward_canary_loop`, `_steward_status`, the `/v1/steward` routes, steward delete protection, `get_inference_assessment`. |
| `master/main.py` | `_maintain_steward_placement`, `_maintain_steward_upgrade`, `_place_steward_model`, `steward_candidate_is_servable`, proposal ordering and decisions, `_execute_approved_steward_action`, restart, cancellation and failover passes, expiry and staleness passes. |
| `master/steward_staleness.py` | Pure checks that say why a proposal no longer fits, shared by the staleness pass and approval. |
| `master/inference_assessment.py` | `assess_inference`: the read-only workload assessment. |
| `shared/models/inference_assessment.py` | Assessment request and result models. |
| `shared/types/steward_actions.py` | The four action types, `StewardActionProposal`, its statuses and the pruning rule. |
| `store/config.py` | `IntelligentFabricConfig`: `enabled` and `steward_models`. |
| `extensions/steward.py` | The extension tool facet: discovery, filtering and guarded invocation. |
| `recovery/record.py` | Records the proposal audit for restart recovery and makes restored proposals terminal. |
| `dashboard-react/src/components/pages/StewardChatView.tsx`, `components/steward/` | The dashboard chat, prompt, proposal cards and proposal visibility. |

## What it stores

| What | Where | Owner |
|---|---|---|
| The steward instance | `State.instances`, marked by `BaseInstance.system_role = "steward"` | Master (invariant pass) |
| Proposals and their audit | `State.steward_action_proposals`, set by `StewardActionProposalChanged`; at most about 128 retained | Master orders; every node applies |
| The master's ordered proposal copy | `Master._ordered_steward_proposals`, seeded from State when a master starts | Elected master, in memory |
| Effects already issued, teardowns issued, reserved placements | `_steward_dispatched_effect_issued`, `_steward_restart_teardown_issued`, `_steward_reserved_placements` | Elected master, in memory; empty after failover by design |
| Upgrade progress | `_steward_upgrade_*` fields and the one-minute placement pacing | Elected master, in memory |
| Canary failure count | `StewardCanaryState` on the API | Each API node, in memory |
| Live turns for cancel-by-ID | `API._steward_turns` (weak references) | Each API node, in memory |
| Mode and preference list | `intelligent_fabric` in `skulk.yaml` | Cluster settings, synced to every node |
| Documentation index | Process-cached in `api/steward_docs.py` | Each API node, built on first search |
| Proposal audit across a full restart | Each node's restart recovery record (`cluster-intent.json`) | Each node; restored as terminal history |
| Conversations, dismissed proposals | Browser chat history and browser storage | The dashboard, per browser |

Conversation history is never stored by the server: the client sends it with
every turn.

## How it connects

- **Commands:** `ProposeStewardAction` and `DecideStewardAction` on `COMMANDS`;
  `PlaceInstance` (with `system_role`), `DeleteInstance` and `FailInstance` for
  the steward's own lifecycle; `TextGeneration` with `target_instance_id` for
  every turn step and canary probe. See [State and events](./state-and-events.md).
- **Events:** `StewardActionProposalChanged`; the ordinary instance placement
  and deletion events; `InstanceFailureRecorded` after a canary teardown.
- **Download commands:** `StartDownload` for upgrade prestaging and
  `CancelDownload` with an attempt ID for approved cancellations, on
  `DOWNLOAD_COMMANDS` (see [Model store and downloads](./model-store.md)).
- **Telemetry:** `NodeResources.api_available` chooses the canary prober; live
  download records drive status, staleness and cancellation targeting.
- **Endpoints:** `POST /v1/chat/completions` with `skulk/steward`,
  `GET /v1/models` (flagged entry), `GET /v1/steward`,
  `GET /v1/steward/proposals`,
  `POST /v1/steward/proposals/{proposal_id}/decision`,
  `POST /v1/cancel/{command_id}`, `DELETE /instance/{instance_id}` (409 for the
  steward), `GET /models/assessment`. Full contracts are in the
  [API guide](../api-guide.md).
- **Other parts:** [Placement and memory](./placement-and-memory.md) for every
  steward placement and the assessment;
  [Text inference](./text-inference.md) for the generation path;
  [Cluster membership and election](./cluster.md) for failover;
  [Restart recovery](./restart-recovery.md) for the proposal record;
  [Extensions and capabilities](./extensions.md) for middleware and steward
  tools; [Operator identity](./operator-identity.md) for the operator gateway
  that grants mutation authority; [Diagnostics](./diagnostics.md) for the views
  the read tools wrap; [Dashboard](./dashboard.md).
- **Lookup detail:** the
  [reference](../architecture-reference.md#intelligent-fabric-internal-steward-role).

## Rules it keeps

- **The model never holds a mutating tool.** It can only record an inert,
  expiring proposal, and only a separately authorized person's decision,
  ordered by the master, turns that into an action. A model that misreads the
  cluster can therefore waste attention but cannot change anything.
- **Exactly one steward while the mode is on, none while it is off.** The
  master re-establishes this on every planning pass, which is also why
  failover and node loss need no special code.
- **Every turn starts from fresh cluster state.** The harness fetches it
  itself and refuses to generate without it, so no answer starts from the
  model's memory or an old conversation.
- **Evidence is copied, not reconstructed.** Counts, memory figures and
  lifecycle buckets are computed by code and must be quoted, so a small model
  cannot miscount nodes or call a ready model "placing".
- **Unknown is never zero.** Missing or malformed evidence gives a null count
  and an answer that says it could not tell.
- **Approval revalidates the exact reviewed target.** The cluster moves while
  a proposal waits; the action runs only against the instance, card or
  download attempt the person actually reviewed.
- **System placements are outside the action surface.** No proposal can stop
  or restart the steward or any future system role, and no caller can create
  one.
- **Effects happen once.** Placements are reserved before State echoes them,
  stop and cancellation wait for their decision to be durable, and failover
  recovery reissues a missing effect exactly once, keyed by command and
  instance IDs.
- **Health is checked by code.** The canary's verdict is a deterministic shape
  and deadline check, and its repair is the ordinary teardown and re-place.
- **The resident brain is internal.** It is left out of routine summaries,
  operator instance lists, model-count answers and restart records.

## Limits

- **Assessment and answers are estimates and readings, not guarantees.** The
  steward interprets evidence with a model; only the baseline and the fixed
  inventory answers are guaranteed. It is not a general checker for the prose
  it writes.
- **Text workloads only.** The assessment covers text generation; it sizes
  memory, not latency, throughput or startup time.
- **Four basic actions.** Place, stop, restart and cancel download. Placement
  proposals always use pipeline sharding and the ring topology. There is no
  autonomous approval, no per-action grant and no batch approval.
- **Approval is pull-based.** The decision endpoint returns when the command is
  accepted; clients poll the proposal list for the outcome, and `dispatched`
  does not mean the action finished.
- **A whole-cluster restart ends open proposals.** They come back as terminal
  history, not as pending work.
- **Documentation search needs a checkout.** A wheel install has no docs
  directory, and the index reads only top-level `website/docs/*.md` pages, so
  pages in subfolders (such as this one) are not searched.
- **The canary skips busy stewards.** A steward that is stuck while Running is
  left to the worker's stall detection.
- **Upgrades are cautious.** A better brain waits five minutes of stability,
  a full download and 30 idle seconds, and after a swap there is a 30-minute
  cooldown.
- **Configuration knobs:** `intelligent_fabric.enabled` and
  `intelligent_fabric.steward_models` in `skulk.yaml`;
  `SKULK_FABRIC_CAPABILITIES_DISABLE=1`, the kill switch (read by the master
  for approved actions, and by each API node for extension proposal tools).
  The kill switch does not stop the steward from creating its own proposals;
  it makes every approval fail.
