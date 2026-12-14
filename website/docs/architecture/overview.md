---
id: overview
title: System map
---

<!-- Copyright 2025 Foxlight Foundation -->

This page is the map of Skulk: what its parts are, how they connect, and where
to read more about each one. It is meant to be read in one sitting. Each part
links to its own page for the detail.

## What Skulk is

Skulk turns the computers you own into one machine for running AI models. You
install it on each computer; the copies find each other on your network and
form a **cluster**. You then ask the cluster for a model, and Skulk decides
which computers run it, downloads it, starts an **engine** (the program that
actually runs the model), and serves it through an API compatible with OpenAI,
Ollama and Claude clients, plus its own dashboard.

A model can run on one computer, or be split across several when no single one
has the memory. Skulk serves text, images, video, music, speech, embeddings
and source separation, on Apple Silicon (MLX and Metal), NVIDIA (CUDA), AMD
(ROCm and Vulkan) and plain CPUs.

## The cluster

```mermaid
flowchart LR
  subgraph Cluster["Your cluster"]
    direction LR
    A["Node A<br/><sub>elected master,<br/>worker, API</sub>"]
    B["Node B<br/><sub>worker, API</sub>"]
    C["Node C<br/><sub>worker only</sub>"]
    S["Model store<br/><sub>on one node</sub>"]
    A <--> B
    B <--> C
    A <--> C
    S -.- A
  end
  Client["Your apps,<br/>dashboard, phone"] --> B
  Cluster --> Registry["registry.foxlight.ai<br/><sub>signed model catalog</sub>"]
  Cluster --> Apps["skulkapps.foxlight.ai<br/><sub>capabilities</sub>"]
  Cluster --> Engines["engines.foxlight.ai<br/><sub>add-on engines</sub>"]
  Cluster --> HF["Hugging Face<br/><sub>model files</sub>"]
  Phone["Paired phone"] --> Relay["relay.foxlight.ai"] --> A
```

- **Every computer runs the same Skulk build.** A node is one Skulk process.
  All nodes in a cluster must run the same version and source build; mixed
  versions are a deployment window, not a supported mode.
- **One node is the master.** The nodes elect it. The master puts every change
  to the cluster's shared state in order and decides where models run. If it
  disappears, the others elect another and carry on from the same state.
- **Any node with an API can take a request.** The answer streams straight
  from the node running the model to the node that took the request, not
  through the master.
- **One node holds the model store.** It downloads each model once, and the
  others fetch from it.

## Inside one node

```mermaid
flowchart TB
  subgraph Node["One Skulk node (one process)"]
    Router["Router<br/><sub>libp2p and Zenoh,<br/>via Rust bindings</sub>"]
    Election["Election"]
    Master["Master<br/><sub>only on the elected node</sub>"]
    Worker["Worker<br/><sub>unless --no-worker</sub>"]
    Downloads["Download coordinator"]
    API["API and dashboard<br/><sub>unless --no-api</sub>"]
    Telemetry["Telemetry view"]
    Store["Model store server<br/><sub>on the store node</sub>"]
    Router <--> Election
    Router <--> Master
    Router <--> Worker
    Router <--> API
    Router --> Telemetry
    Worker --> Downloads
    Downloads <--> Store
  end
  Worker --> Runners["Runner processes<br/><sub>one per placed model shard,<br/>each driving an engine</sub>"]
```

| Component | What it does | Code |
|---|---|---|
| Router | Carries every message between nodes. Control and telemetry go over libp2p; model output and media go over Zenoh by default. | `routing/`, `rust/networking` |
| Election | Picks the master. Every node takes part. | `shared/election.py` |
| Master | Puts commands in order as events, keeps the cluster state, places models. Runs only on the elected node. | `master/` |
| Worker | Downloads models, starts and supervises runners, reports what the node has. | `worker/` |
| Runners | Separate processes, one per placed shard of a model, each driving one engine. | `worker/runner/` |
| Download coordinator | Fetches model files, from the model store or Hugging Face. | `download/` |
| API | The HTTP API and the dashboard it serves. | `api/`, `dashboard-react/` |
| Telemetry view | The latest readings from every node: memory, GPUs, heartbeats, downloads. | `shared/types/telemetry.py` |
| Model store | Downloads each model once and serves it to the other nodes. | `store/` |

## The four planes

Everything that crosses between nodes travels on one of four planes. Each plane
has its own rules and its own queues inside Skulk. Telemetry, election and
model output also have their own transport queues, so a flood of readings or
tokens cannot hold up control or election traffic. Authority messages have
their own queue inside Skulk but share the default gossip transport with
ordinary control traffic.

| Plane | What travels | Ordered? | Kept? | Topics |
|---|---|---|---|---|
| **Control** | Commands, the events that change cluster state, election, downloads, state sync | Commands and events: yes, by the master. Election, download and connection messages are handled directly by the nodes that receive them. | Events only, in the event log | `COMMANDS`, `GLOBAL_EVENTS`, `LOCAL_EVENTS`, `LOCAL_EVENT_RECEIPTS`, `ELECTION_MESSAGES`, `DOWNLOAD_COMMANDS`, `STATE_SYNC_MESSAGES`, `CONNECTION_MESSAGES` |
| **Telemetry** | Each node's latest readings: resources, heartbeat, downloads in progress, installed models | No; latest value wins | No | `TELEMETRY` |
| **Data** | Model output, media in and out, realtime audio, traces | Per stream | No | `DATA`, `PROVIDER_DATA`, `REALTIME_AUDIO`, `SPEECH_MEDIA`, `VISION_MEDIA`, `OUTPUT_MEDIA`, `TRACE_DATA` |
| **Authority** | Signed votes for operator identity and device authority | By its own consensus | Its own log | `AUTHORITY_MESSAGES` |

Rules that follow from this:

- **Cluster state changes only through events.** `State` is rebuilt by applying
  events in order with a pure function (`shared/apply.py`). Anything not in an
  event is not cluster state.
- **Bytes never enter the event log.** Tokens, images, audio and video travel
  on the data plane. Events carry only what is needed to agree on what
  happened.
- **Telemetry is an observation, not a decision.** The master reads it (free
  memory, GPU readings, heartbeats) when it places a model or decides a node
  is gone, and records what it decided as an event. Telemetry itself can be
  lost or arrive late, and is never replayed.
- **Secrets and authority stay off the shared state.** Operator identity,
  paired devices and their keys live in their own encrypted store and signed
  log, never in `State`, telemetry or diagnostics.

The full list of topics with their message types is in the
[reference](../architecture-reference.md#pubsub-topics).

## The life of a request

A model is placed first, then asked. Placing it:

1. **Someone asks for the model to run,** from the dashboard or with
   `POST /place_instance`. The request becomes a placement command to the
   master.
2. **The master places it.** It chooses computers with enough memory and a
   suitable engine, and announces the placement as events.
3. **Workers start runners.** Each chosen node's worker downloads what it
   lacks, starts a runner process, and the runner loads the model into its
   engine.

Then a chat request, from the client to the answer:

1. **The API takes it.** Any node with an API accepts the request, turns it
   into Skulk's internal form, and checks the model's card for what the model
   can do. If the model isn't running, the request is refused rather than
   placing the model.
2. **The master assigns it.** The API sends a command to the master, which
   picks a running instance of the model (or the one the caller named) and
   records the task as an event. The worker on that instance's node hands the
   task to its runner.
3. **The answer streams back.** The runner sends output on the data plane
   directly to the API node that took the request, which streams it to the
   client.

Images, video, music and speech follow the same shape. Their inputs and
results travel as media on the data plane, and long jobs (video, music,
separation) are held as jobs the client polls.

## The parts

Each row is one part of the system, with a one-line summary and where its code
lives (under `src/skulk/` unless it says otherwise). Sizes are lines of code
on `dev`, rounded, to show where the weight is. Each part has its own page. A
page not yet written points to where its part is described in the
[architecture narrative](../architecture.md) today.

| Part | What it does | Code | Size |
|---|---|---|---|
| [Networking and routing](./networking.md) | Finding peers, gossip, the Zenoh data plane, encryption between nodes | `routing/`, `connectivity/`, `rust/networking` | 6k Python, 4k Rust |
| [Cluster membership and election](./cluster.md) | Who is in the cluster, who is master, when a node is gone | `shared/election.py`, `shared/topology.py` | small |
| [State and events](./state-and-events.md) | The event log, `State`, how a new master takes over | `shared/apply.py`, `shared/types/`, `master/main.py` | 11k in types |
| [Placement and memory](./placement-and-memory.md) | Choosing computers and engines, memory admission, context sizing | `master/placement*.py`, `shared/models/*memory*.py` | part of master's 12k |
| [Workers and runners](./workers-and-runners.md) | Downloads, runner processes, the generation loop | `worker/`, `worker/runner/` | 43k |
| [Built-in engines](./engines.md) | MLX, llama.cpp, llama-server, vLLM, Comfy, stable-diffusion.cpp, audio.cpp, ACE-Step, Demucs, MLX video | `worker/runner/<engine>/`, `provisioning/` | part of the runners, plus 9k provisioning |
| [Add-on engines](./add-on-engines.md) | Signed engine packages installed on demand; TensorFold today | `engines/`, `provisioning/engine_*.py`, `worker/runner/engine_package/` | 6k |
| [Model catalog](./model-catalog.md) | Model cards, the signed registry, installed cards, capability profiles | `shared/models/` | 11k |
| [Model store and downloads](./model-store.md) | Downloading once, serving to nodes, staging, reconciliation | `store/model_store*.py`, `download/` | 15k |
| [Text inference](./text-inference.md) | The request path, API formats, tool-call and reasoning handling | `api/main.py`, `api/adapters/`, `worker/engines/` | 22k in the API core |
| [Media](./media.md) | Image, video and speech jobs, and how media travels | `api/video_*`, `api/realtime.py`, `worker/runner/` | 2k in the API, plus runners |
| [Music and source separation](./music-and-separation.md) | Music generation and editing, and splitting a song into stems | `api/music_*`, `api/separation_*`, `worker/runner/ace_step/`, `worker/runner/demucs/` | 4k in the API, plus runners |
| [Model preservation](./preservation.md) | Private archives, recovery kits, public copies, mirrors, peer sharing | `store/preservation*`, `store/mirror*`, `store/peer*`, `store/discovery*` | 17k |
| [Extensions and capabilities](./extensions.md) | Plugins, the capability store, managed owners, setup | `extensions/` | 24k |
| [Native calls and delegated inference](./native-calls.md) | Signed capability calls and inference through installed capabilities | `extensions/native_*`, `api/native_*`, `api/inference_*` | 8k |
| [Operator identity and remote access](./operator-identity.md) | Stable identity, phone pairing, the relay, Tailscale | `operator/`, `connectivity/`, `api/operator_*` | 14k |
| [Steward](./steward.md) | The built-in operator assistant and its proposals | `api/steward*.py` | 4k |
| [Restart recovery](./restart-recovery.md) | Bringing models back after a restart or a machine's return | `recovery/` | 1k |
| [Node facts and doctor](./node-facts.md) | What a node has (GPUs, engines), and `skulk doctor` | `facts/`, `doctor/` | 4k |
| [Dashboard](./dashboard.md) | The web interface | `dashboard-react/` | 46k TypeScript |
| [Diagnostics and observability](./diagnostics.md) | Health, diagnostics endpoints, tracing, logging, performance envelopes | `api/node_health.py`, `shared/tracing.py`, `shared/logging.py` | spread across parts |

## Services outside Skulk

| Service | What Skulk uses it for | How Skulk trusts it |
|---|---|---|
| `registry.foxlight.ai` | The signed model catalog: which models exist and their cards | Verified from a root key shipped in Skulk (TUF) |
| `skulkapps.foxlight.ai` | Capabilities you can install | Its own TUF root, shipped in Skulk |
| `engines.foxlight.ai` | Add-on engine builds | A publisher key trusted through the capability store |
| `wheels.foxlight.ai` | Python packages Foxlight builds: engine wheels, forks | Pinned versions and hashes |
| `relay.foxlight.ai` | Reaching your cluster from a paired phone away from home | The relay carries only encrypted bytes |
| Hugging Face | The model files themselves | Pinned to exact revisions |

## Rules that hold everywhere

- **Same build everywhere.** Every node in a cluster runs the same version and
  source build before serving work.
- **Compatible untested hardware stays eligible.** Testing adds confidence; it
  never shrinks the list of machines a model may run on.
- **Model truth and platform truth are separate.** A model card says what a
  model is and can do; engines and nodes say what this machine can run.
- **Memory fit is worked out for the actual configuration**: the engine, its
  settings, the context and the concurrency, with the same figures in
  placement and on the worker.
- **Everything downloaded is pinned or signed.** Model revisions, catalog
  cards, capabilities and engine builds are checked before use.
- **Payloads stay off the event log, and authority stays off `State`.**

## Where to read next

- [Architecture narrative](../architecture.md): the older single-page
  description, being split into the part pages above. Where a part's page is
  written, that page is the current description.
- [Architecture reference](../architecture-reference.md): lookup tables for
  topics, events, commands, endpoints and settings.
- [API guide](../api-guide.md): every endpoint.
- [Add-on engines](../add-on-engines.md): installing and managing engine
  packages.
