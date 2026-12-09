---
id: engines
title: Built-in engines
---

<!-- Copyright 2025 Foxlight Foundation -->

An **engine** is the program that actually runs a model: it loads the weights,
takes a request and produces tokens, pixels or audio. Skulk names twelve
engines in its own code (`EngineType` in `shared/backends.py`), each driven by
its own runner inside a runner process. This page covers what each built-in
engine serves, how a node gets it, how Skulk keeps it pinned and identified,
and what each one does differently. Engines that reach a node as signed
packages instead are on [Add-on engines](./add-on-engines.md); how a runner
process is started and supervised is on
[Workers and runners](./workers-and-runners.md).

## How it works

### The engines at a glance

A node advertises the engines it can run as **backend tags** of the form
`<engine>-<compute>` (for example `mlx-metal`, `llama_server-vulkan`,
`vllm-cuda`), plus the bare engine name. The compute part is the accelerator
lane: `metal`, `cuda`, `rocm`, `vulkan` or `cpu`. Placement matches a card's
compatible engines against these tags (see
[Placement and memory](./placement-and-memory.md)).

| Engine | Serves | Platforms and lanes | Nodes | How it runs | How it is provisioned |
|---|---|---|---|---|---|
| `mlx` | Text, vision, images (mflux), embeddings (through a Transformers runner) | Apple Silicon macOS, Metal | Text and images across nodes (ring or RDMA); embeddings single | In-process in the runner | Python dependencies installed with Skulk |
| `mlx_audio` | Speech: text to speech, transcription, realtime transcription | Apple Silicon macOS, Metal, when `mlx_audio` imports | Single | In-process | Python dependency installed with Skulk |
| `audio_cpp_speech` | Speech on nodes without `mlx_audio`: text to speech, transcription, realtime transcription | Linux and Windows CPU, Vulkan and CUDA | Single | Managed `audiocpp_server` subprocess behind a proxy | Pinned Foxlight wheel installed on demand, or operator binary |
| `llama_cpp` | GGUF text and vision | Any node with `llama-cpp-python`; CPU, or the GPU lane its build was compiled for | Single | In-process (`llama-cpp-python`) | Optional `llama-cpp` extra, built by the operator for a GPU |
| `llama_server` | GGUF text, vision (pinned projector), embeddings | Linux CUDA, Vulkan, CPU; Windows CUDA, Vulkan, CPU; macOS Metal (embeddings only); other lanes with an operator binary | Single, or many through llama.cpp RPC | Managed `llama-server` subprocess behind a proxy | Pinned upstream build, Foxlight engine wheel, or operator binary |
| `vllm` | Text, with tools and reasoning parsers | Linux NVIDIA (x86_64, aarch64), Linux AMD ROCm (x86_64); one GPU | Single | Managed `vllm serve` subprocess | Managed runtime installed on first use, or operator binary |
| `comfy` | Video | Linux NVIDIA (CUDA); Linux AMD Strix Halo (ROCm) | Single | Managed ComfyUI server subprocess | Managed environment installed on first use, plus Foxlight extension wheels |
| `mlx_video` | Video (LTX-2.5) | Apple Silicon macOS, Metal | Single | One isolated native process per render | Foxlight wheel installed on first use |
| `stable_diffusion_cpp` | Images (native profiles) | macOS Metal; Linux CUDA, Vulkan, ROCm; Windows CUDA, Vulkan; exactly one GPU, never CPU | Single | Resident authenticated loopback server | Foxlight wheel installed on first use, or operator binary |
| `audio_cpp` | Music (GGUF) | CPU and Metal on macOS; CPU, Vulkan, CUDA on Linux and Windows; ROCm with an operator binary | Single | Managed audio.cpp server subprocess | Foxlight wheel prepared when a music model mounts, or operator binary |
| `ace_step` | Music generation and editing (native ACE-Step) | CPU and Metal on macOS; CPU, CUDA on Linux x86_64/aarch64 and Windows x86_64; ROCm on Linux x86_64 | Single | Isolated native process on a sealed Python | Fixed Foxlight package prepared when a model mounts |
| `demucs` | Source separation | CPU on macOS, Linux and Windows; Metal on macOS | Single | Isolated native process on a sealed Python | Fixed Foxlight package prepared when a model mounts |
| `test_video` | Synthetic test video | Any node, CPU | Single | In-process | Built in; advertised only with `SKULK_TEST_VIDEO_ENGINE` |

Only `mlx` and `llama_server` can serve one model across several nodes
(`engine_supports_multi_node`); every other engine is single-node. Some
platform limits live in code rather than on cards
(`platform_compatible_backends`): vision runs only on `mlx`, `llama_cpp`, and
`llama_server` with a pinned projector; speech only on `mlx_audio` and
`audio_cpp_speech`;
embeddings only on `mlx` and `llama_server`; music on `audio_cpp` or, for a
native profile, `ace_step`; separation only on `demucs`; native image profiles
only on `stable_diffusion_cpp`. The [Media](./media.md) page covers what the
media engines are asked to do.

### How a node comes to offer an engine

There are four ways an engine reaches a node, chosen by how large it is and
how often it is needed:

```mermaid
flowchart TB
  B["Installed with Skulk<br/><sub>mlx, mlx_audio, test_video,<br/>llama_cpp extra</sub>"] --> Adv["Advertised backend tags"]
  S["Wired at startup<br/><sub>llama-server downloaded if missing;<br/>cached audio.cpp, vLLM,<br/>native image, Comfy reused</sub>"] --> Adv
  O["Installed on demand<br/><sub>comfy, vllm, mlx_video,<br/>stable_diffusion_cpp</sub>"] -- "advertised as on-demand,<br/>installed by InstallEngine" --> Adv
  P["Prepared before a mount<br/><sub>audio_cpp, ace_step, demucs</sub>"] -- "Prepare* command,<br/>verified, then advertised" --> Adv
```

1. **Installed with Skulk.** MLX, mlx-lm (a Foxlight fork wheel), mlx-vlm,
   mflux and mlx-audio are ordinary dependencies on macOS. `llama-cpp-python`
   is the optional `llama-cpp` extra; a plain install builds its CPU backend,
   so a GPU node builds it from source with the backend selected and may
   declare it with `SKULK_LLAMA_CPP_BACKENDS`. `deployment/cuda/install-deps.sh`
   and `deployment/rocm/install-deps.sh` are recipes that set up such nodes.
2. **Wired at startup.** Before the worker starts, `main.py` calls
   `ensure_llama_server` (which downloads the pinned build if none is on disk),
   `ensure_comfy` and `rehydrate_cached_audio_cpp`, and the facts probe reuses a
   completed vLLM runtime (`rehydrate_vllm`) and a cached native image package
   (`rehydrate_native_image`). Only llama-server is ever downloaded at
   startup. Management-only nodes skip all of this.
3. **Installed on demand.** Comfy, vLLM, MLX video and the native image engine
   are large and most nodes never use them. A node that *could* install one
   advertises its tags in both `NodeResources.backends` and
   `NodeResources.on_demand_backends`, with the build it would install in
   `installable_engine_builds`, without downloading anything. Placement treats
   it as capable, prefers a node that already has the engine when nothing more
   important separates two candidates, and the placement preview and the
   `POST /place_instance` dry run carry an `engine_install` notice with the
   approximate size (`engine_install_notice`: about 7 GB for Comfy, 8 GB for
   vLLM, 128 MB for MLX video). When the instance lands, the worker plans an
   `InstallEngine` task beside the model download and holds `LoadModel` until
   it finishes (`worker/plan.py::_engine_needs_install`).
4. **Prepared before a mount.** The native audio engines are prepared by an
   explicit command the API sends when a music or separation model mounts
   (`PrepareAudioCpp`, `PrepareAceStep`, `PrepareDemucs`), ordered as
   `*PreparationRequested` and `*PreparationCompleted` events. A lane is
   advertised only after its package has been verified and actually probed on
   the device. The mount flow is on [Music and source separation](./music-and-separation.md).

An on-demand install is offered only when every gate holds: the node fully
participates, is online, has not set `SKULK_NO_ENGINE_AUTOPROVISION=1`, has no
explicit binary override for that engine, has the tools the installer needs
(`uv`; Comfy also needs `git`), video models are enabled for the video engines
(`SKULK_ENABLE_VIDEO_MODELS`, on by default), and a published build matches
the host. A node never promises an install it cannot do.

The worker runs one install job per engine (per exact build for the
build-bound engines), shared by every instance waiting for it
(`Worker._start_engine_install`). The job runs in a thread, refreshes the
node's facts afterwards, checks that the engine now reports as installed, and
publishes fresh resources at once. A failure gives every waiting instance up
with the `engine_install_failed` code and the failing step; the next placement
tries again. A worker that shuts down mid-install, including one replaced
after a master change, tells the installer to stop its commands and returns;
the next worker plans the install again. Because a runner process can start
before the install finishes, each runner looks its engine up on disk rather
than trusting its inherited environment, and a runner that finds none fails
with the `engine-not-installed` marker and is not relaunched.

### How an engine build is identified and stamped

An **engine build** is the exact bytes an engine runs, named by an identity
string. The node reports one per advertised tag in
`NodeResources.engine_builds` (`facts/inventory.py::engine_build_inventory`):

| Engine | Build identity |
|---|---|
| `mlx`, `mlx_audio`, `llama_cpp` | The installed Python distribution, for example `mlx@0.32.4` |
| `llama_server` | `llama.cpp@sha256:<binary digest>` |
| `vllm` | Managed: `vllm@<version>/recipe@sha256:<recipe digest>`; explicit binary: `vllm@<version>` from `--version` |
| `comfy` | `comfy@<checkout commit>/torch@<torch version>`, plus `/extension@sha256:<payload>` when an extension wheel is installed |
| `stable_diffusion_cpp` | `stable_diffusion_cpp@sha256:<payload digest>` (executable plus bundled runtime files) |
| `mlx_video` | `mlx_video@sha256:<payload digest>` |
| `audio_cpp` | `audio.cpp@sha256:<executable digest>`, per lane |
| `ace_step`, `demucs` | `ace_step@sha256:<payload>`, `demucs@sha256:<payload>` |

`SKULK_ENGINE_BUILDS` (JSON) can name a build for an engine with no measured
identity, but never overrides a measured one: native image, MLX video,
audio.cpp, a managed vLLM recipe and a verified Comfy extension keep the
identity Skulk measured.

For engines where the exact bytes matter, placement stamps the build onto the
shard as `resolved_engine_build`: music, separation, native image, MLX video,
vLLM, Comfy and engine packages. A node about to install an on-demand engine
is stamped with the build it will install. The runner then refuses to serve
with anything else:

- the vLLM runner refuses an explicit binary that conflicts with a stamped
  managed recipe, and refuses to substitute another recipe when the stamped
  one is missing (`resolve_vllm_runtime`);
- the native image and MLX video runners look up exactly the stamped build in
  their caches (`prepared_native_image`, `prepared_runtime`);
- Comfy verifies the stamped extension payload before launch;
- audio.cpp rehashes and probes its executable before every server start
  (`verify_audio_cpp_launch`);
- ACE-Step and Demucs bind the stamped payload into their native policies.

An existing instance keeps its build across upgrades: a newer default changes
only new placements. Engines without a stamped build (MLX, in-process
llama.cpp, llama-server) are bound instead by the stamped backend tag and, for
llama-server, the stamped slot settings.

### MLX and MLX audio

MLX runs inside the runner process on Apple Silicon. Every Mac advertises
`mlx` and `mlx-metal`; a Mac where `mlx_audio` imports also advertises
`mlx_audio` and `mlx_audio-metal`. There is no server and nothing to
provision beyond Skulk's own dependencies.

Under the `mlx` tag sit several runners: the text and vision runner
(`worker/runner/llm_inference/`, with mlx-lm and mlx-vlm), the image runner
(`worker/runner/image_models/`, mflux, which can split across nodes), and the
embedding runner (`worker/runner/embeddings/`, which uses Transformers and
torch because BERT-style encoders do not load in mlx-lm). The speech runner
(`worker/runner/speech/`) serves `mlx_audio`: its `runner.py` is the
`mlx_audio` half of a runner whose lifecycle and output contract live in an
engine-neutral shell, `shell.py`. Generation, batching,
speculative decoding and tool parsing are on
[Text inference](./text-inference.md); multi-node pipeline and tensor
parallelism, Metal wired and cache limits, and `MLX_METAL_FAST_SYNCH` are on
[Workers and runners](./workers-and-runners.md); speech is on
[Media](./media.md).

**KV cache backends.** MLX is the only built-in engine with a choice of
attention cache format. `inference.kv_cache_backend` in `skulk.yaml` sets
`SKULK_KV_CACHE_BACKEND` on each node unless the node's own environment
already sets it (`main.py`); the runner and memory admission resolve the same
value (`resolve_engine_memory_settings`):

| Backend | What it is |
|---|---|
| `default` | Standard MLX cache at full precision |
| `mlx_quantized` | Upstream MLX quantized cache; needs `SKULK_KV_CACHE_BITS` (2, 3, 4, 6 or 8) |
| `turboquant`, `turboquant_adaptive` | Random orthogonal rotation plus scalar quantization (key and value bits 2 to 4); the adaptive form keeps edge layers at full precision |
| `optiq` | Rotated-space attention, with full-precision edge layers |

The choice changes memory footprint and decode speed, and placement charges
the real packed size only for known layouts. The trade-offs and model
constraints are in [KV cache backends](../kv-cache-backends.md). Every other
built-in engine uses a fixed two-byte cache: llama-server is launched with
`--cache-type-k f16 --cache-type-v f16`, and vLLM with `--kv-cache-dtype auto`.

### In-process llama.cpp (`llama_cpp`)

The `llama_cpp` runner (`worker/runner/llama_cpp/`) loads a GGUF through
`llama-cpp-python` inside the runner process, with every layer offloaded to
whatever GPU backend the binding was compiled for. It is single-node: the
Python binding cannot drive llama.cpp's RPC backend, and the runner refuses a
world size above one.

What a node advertises comes from the facts probe
(`facts/derive.py::_derive_llama_cpp`): the lanes declared in
`SKULK_LLAMA_CPP_BACKENDS`, or, with no declaration, `cuda` for an NVIDIA GPU
and both `vulkan` and `rocm` for an AMD GPU when the binding reports GPU
offload, and `cpu` otherwise. A declared GPU lane on a binding with no GPU
offload compiled in is a loud `backend_override_conflict` and the node
advertises `cpu` only, so a CPU wheel that replaced a GPU build cannot pose as
a GPU node.

Flash Attention is on by default because it avoids slow padded and full-size
sliding-window cache paths in interleaved-attention models;
`SKULK_LLAMA_CPP_FLASH_ATTN=0` turns it off for a build without the kernels.

Generation is strictly serial, because the binding's `Llama` object allows one
call at a time, but it goes through the shared dispatch loop at width one, so
admission is bounded, cancellation is race-safe, and every generation reports
its node and concurrency to the performance envelopes. Thinking controls a
GGUF template reads are passed through a per-request wrapper around the Jinja
formatter (`TemplateKwargFormatter`), which the serial dispatch makes safe.

The bundled llama.cpp in the binding trails the managed llama-server pin by
months. A family that needs a newer llama.cpp is kept off `llama_cpp` and
served only by `llama_server` (`_FAMILY_GATED_ENGINES`); the family list is on
[Text inference](./text-inference.md).

### llama-server (`llama_server`)

`llama_server` is a **served** engine: the runner starts an external
`llama-server` process on a loopback port and proxies its OpenAI HTTP API
(`worker/runner/llama_server/runner.py`). Several things exist only in the
server application, not in the library the binding links, so this engine is
the only route to them: native multi-token-prediction speculative decoding,
parallel slots over one shared cache, the dedicated embeddings mode and
multi-node RPC pooling.

#### Provisioning

The build is pinned: `LLAMA_SERVER_PIN` in `provisioning/manifest.py` names an
upstream llama.cpp release, and `LLAMA_SERVER_ARTIFACTS` and
`WINDOWS_LLAMA_SERVER_ARTIFACTS` record each archive's SHA-256. Pinning makes
an upstream behavior change arrive only when the pin is deliberately advanced,
and a checksum mismatch aborts the install.

`ensure_llama_server` (`provisioning/llama_server.py`) runs at startup, and
under `skulk doctor --fix`, in this order:

1. **An explicit `SKULK_LLAMA_SERVER_BIN` always wins**, and provisioning does
   nothing. An invalid override is never masked by a managed binary; it stays
   a loud `invalid_engine_binary` conflict in node health.
2. **An installed Foxlight engine wheel** outranks downloading.
   `skulk-llama-server-cuda` (Linux x86_64 for NVIDIA compute capability 8.0
   and newer, and Linux aarch64 for exactly GB10's 12.1) and
   `skulk-llama-server-vulkan` carry the binary and the `ggml-rpc-server`
   donor behind small shims; the wheel version `0.<build>.<revision>` must
   package the pin, and the CUDA wheel must meet
   `LLAMA_SERVER_CUDA_MIN_REVISION`. They are published on the Foxlight index
   (`wheels.foxlight.ai`) because the CUDA wheel exceeds PyPI's size limit.
3. **On an NVIDIA node with no usable CUDA wheel**, Skulk installs it on demand
   with `uv`. A runtime that cannot write its own environment (the read-only
   operating-system packages) installs it for the running user instead, from
   the exact index URL checked against the published SHA-256, into a per-pin
   directory with launcher scripts that set the library path. Startup prefers
   an environment CUDA wheel, then that user install, then any other wheel.
4. **Otherwise the checksum-verified tarball** for the node's variant chain
   (`select_variant_chain`): Linux NVIDIA tries CUDA then Vulkan (no upstream
   Linux CUDA archive is consumed, so this falls to Vulkan), Linux AMD Vulkan,
   Linux Intel Vulkan then CPU, no GPU CPU; Windows NVIDIA tries CUDA (with
   its `cudart` runtime archive) then Vulkan then CPU, AMD and Intel Vulkan
   then CPU, checking each GPU build with `--list-devices` before keeping it;
   Apple Silicon takes the Metal build; Intel Macs take nothing. Each archive
   is extracted in a staging directory and renamed into
   `SKULK_ENGINES_DIR/llama-server/<pin>/<variant>`, so a half-finished
   install is never used.

The binary path is exported as `SKULK_LLAMA_SERVER_BIN` for the process, so
runners inherit it. A build already on disk is wired without the network. A
provisioning failure, such as no network, logs a warning and the node starts
without the engine. Supervised startup detects an
installed engine wheel and syncs with `uv sync --inexact` so a restart does
not remove it.

The facts probe then validates the binary like any other: its own
`--list-devices` report decides which lanes it advertises. On a Mac the only
lane is `llama_server-metal`, advertised only when the probe sees a Metal
device, and it serves **embedding cards only**: MLX keeps chat on the Apple
GPU, and a bare `llama_server` tag on a chat card never expands to the Metal
lane (`_EMBEDDING_ONLY_LANES`).

#### Runner and lifecycle

The runner builds the command from the stamped shard: `-ngl 99` for a GPU
lane, `-ngl 0` for a CPU or bare tag (matching the pool admission used),
`-c` with the stamped context window, `--jinja` so the GGUF's own template
handles tool calls and reasoning, `--no-reasoning-preserve` (or
`--reasoning-preserve` for a card that keeps earlier reasoning, such as
Qwen 4), `--lazy-mode on` for a card that names lazily read weights, and
`--rpc` with the donor endpoints when it is the driver of an RPC placement.
It refuses to start if the node's llama-server settings changed since
admission. It waits up to 10 minutes for the server's health endpoint.

The server is tied to the runner's lifetime: `PR_SET_PDEATHSIG` and its own
process group on Linux, the parent watchdog shared with audio.cpp on macOS,
and a kill-on-close Job Object on Windows (see
[Workers and runners](./workers-and-runners.md#shutting-a-runner-down)).
While idle, the dispatch loop checks the server every 2 seconds. A request
the server refuses (a prompt past the window, say) surfaces with the server's
own message, and a context refusal answers 400 rather than 500.

#### Slots and token reservations

Registry GGUF cards list both llama.cpp engines but rank `llama_server` first,
because the served engine keeps several generations in flight against
llama-server's parallel slots, and aggregate throughput then grows with
concurrency instead of staying flat. On a node without a llama-server binary
the preference simply falls through to `llama_cpp`.

`SKULK_LLAMA_SERVER_PARALLEL` (default 16) names how many generations a node
serves at once, and the runner honors it exactly. Above one slot it adds
`--kv-unified`: llama.cpp gives each slot the whole `-c` window only when the
cache is unified, and otherwise an equal share (`n_ctx / N`), which would
silently shrink every request below the window placement stamped and the API
admits against. The unified cache costs no extra memory: the same cells are
shared instead of partitioned.

Because the slots share one pool, the runner gates generation by aggregate
**token reservations**. For each request it asks the server for the exact
rendered prompt length (`/v1/chat/completions/input_tokens`), adds the
request's maximum output (4096 when the caller gave none), and queues the
request first-in, first-out until that reservation fits the pool. FIFO stops
a large request starving behind a stream of small ones. If counting fails, the
request reserves the whole pool and runs alone rather than risk an
underestimate that could exhaust and kill the server.
`SKULK_LLAMA_SERVER_PARALLEL=1` remains an explicit serial option.

The node advertises its slot settings (`NodeResources.llama_server_settings`)
so placement sizes recurrent state and admission for the same slot count it
stamps; see [Placement and memory](./placement-and-memory.md).

#### Speculative decoding

A card opts in with `runtime.served_spec_type` and optionally
`served_spec_n_max`. The runner maps it to `--spec-type`: `draft_mtp` to
`draft-mtp` (the model's own built-in prediction heads, as in Qwen3.6,
DeepSeek and GLM), `draft_eagle3`, `draft_simple`, `draft_dflash` and `ngram`
(`ngram-cache`). It always passes `--spec-draft-n-max` (default 3) so an
engine upgrade cannot change the rollback rows admission reserved.

Some modes need a separate draft model. `draft_simple`, `draft_eagle3` and
`draft_dflash` require one; `draft_mtp` accepts one (Gemma 4 supplies its
assistant this way). A card names it with `served_spec_draft_repo` and
`served_spec_draft_file`; the worker downloads it as a companion and the
runner passes it as `--model-draft`. If a declared draft is unavailable, the
runner serves plain decode rather than failing.
`SKULK_LLAMA_SERVER_FORCE_NO_SPEC=1` forces plain decode on a node for an
on-versus-off comparison; it is a benchmarking knob.

#### Served vision

The served engine serves a GGUF vision card when the card pins one exact
projector (`vision.projector_file` and `vision.projector_size`) at the base
artifact's immutable revision. The runner checks the projector's path, size
and digest against the installed manifest, then passes `--mmproj`, adding
`--no-mmproj-offload` only for a CPU-resolved placement. Vision together with
native speculation runs with one slot until concurrent multimodal serving is
qualified; text-only and non-speculative vision keep the configured slots.
Vision over RPC is a placement rule, on
[Placement and memory](./placement-and-memory.md).

#### Embeddings server

A `TextEmbedding` GGUF card on a `llama_server` lane gets a dedicated server
started with `--embeddings`, one slot, and batch and micro-batch sizes equal
to the stamped window (`embeddings.py::embedding_server_args`). That window is
the card's `context_length`, or less when the node's memory admits less. An
encoder takes its whole input in one pass, and the server's 512-token default
would refuse longer inputs. Pooling comes from the model's GGUF metadata and
vectors are L2-normalized, as llama.cpp does by default, so Skulk passes
neither.

llama.cpp never truncates an over-long input, so the runner truncates first,
at the same window, through the server's own tokenizer (`/tokenize` and
`/detokenize`), and returns vectors in input order. Dispatch is serial to
match the one slot. A GGUF card and the safetensors card of the same model are
different vector spaces: vectors compare only within one card. This is how
embeddings reach Linux GPU and CPU nodes, and GGUF embeddings reach Macs
through the Metal lane.

#### Multi-node RPC

A GGUF model too large for one node can pool several nodes' GPU memory: one
driver runs `llama-server --rpc`, and each donor runs `ggml-rpc-server`
(`worker/runner/rpc_donor/`). The donor binary comes from
`SKULK_RPC_SERVER_BIN`, the engine wheel's shim, or a sibling of
`SKULK_LLAMA_SERVER_BIN`. The RPC protocol changes between llama.cpp
releases, so driver and donors must come from the same pin. Placement and
donor roles are on [Placement and memory](./placement-and-memory.md) and
[Workers and runners](./workers-and-runners.md#multi-node-execution).

### vLLM (`vllm`)

vLLM is the second served engine: the runner starts `vllm serve` and proxies
it (`worker/runner/vllm/runner.py`). Its continuous batching and paged
attention keep latency flat and grow total throughput as concurrent requests
rise, which is where the single-stream engines fall behind; for a single
request on a GPU without native FP4, the llama.cpp engines can be faster. So
vLLM coexists with them, and cards and engine orders choose. Each node reports
its GPU's compute capability and native FP4 and FP8 support in telemetry for
this kind of choice.

#### Provisioning

`provisioning/vllm_runtime.py` installs vLLM from **recipe wheels**: small
Foxlight packages, listed with their SHA-256 in `vllm_manifest.json`, that
each bind one upstream vLLM wheel (mirrored unmodified on the Foxlight index),
the hashes of every binary dependency, and a managed Python. Today they pin
vLLM 0.32.0 on Python 3.12.13 for CUDA 12.9 (Linux x86_64 and aarch64) and
ROCm 7.2.3 (Linux x86_64). The ROCm recipe links the host's ROCm and OpenMPI
libraries, so it is offered only when those libraries are found
(`runtime_prerequisites_present`).

A recipe is selected by the host's real ABI tags and observed GPU vendor,
narrowed by any declared vLLM, llama-server or llama.cpp lanes
(`select_vllm_recipe`); there is no list of tested GPUs. The runtime lives
under `SKULK_ENGINES_DIR/vllm/<version>/<variant>-<arch>-<recipe digest>`,
separate from Skulk and from model weights, so a new recipe installs beside
the old one. First use is protected by a cross-process file lock, a staging
directory that is adopted only when complete, hash, version and GPU checks,
20 GiB of free space, and subprocess groups the worker can stop. A completed
runtime records `provisioned.json`; startup only wires a completed runtime, so
a restart needs no network. `install.sh --with-vllm` installs the same
runtime eagerly. An explicit `SKULK_VLLM_BIN` always wins. Setup for
operators is in the [vLLM guide](../vllm-engine.md).

#### Runner

The command line (`build_vllm_serve_args`) passes the stamped window as
`--max-model-len`, `--tensor-parallel-size 1` (one GPU),
`--max-num-seqs` equal to the runner's admission bound,
`--enable-prompt-tokens-details` so cached prefix tokens can be subtracted,
and `--language-model-only` so a multimodal card does not spend its text
reservation profiling encoders this runner never uses. `--trust-remote-code`
is added when the card permits it.

- **Concurrency.** The runner keeps up to `SKULK_VLLM_MAX_CONCURRENT_REQUESTS`
  (default 32) generations in flight, one streaming request per thread, so
  the server actually sees concurrent requests and batches them. The same
  figure is the node's advertised `vllm_max_concurrent_requests`, which
  placement and the worker use for workspace sizing. A hybrid model refuses to
  start when the sequence cap exceeds its recurrent cache blocks, which is why
  the cap is passed explicitly.
- **Memory share.** `--gpu-memory-utilization` is sized to the placement: the
  footprint Skulk reserved (weights, the window's cache at the artifact's own
  geometry, a 3 GiB runtime allowance and any speculative workspace), as a
  fraction of the device total, capped at the 0.90 default. vLLM can then
  share a GPU and stay inside its reservation. With no cache geometry or no
  readable device total it falls back to 0.90;
  `SKULK_VLLM_GPU_MEMORY_UTILIZATION` pins a share for a dedicated GPU.
- **Context.** Placement caps vLLM windows at 32,768 tokens, because vLLM
  compiles and optimizes its whole declared window at start.
- **Tool and reasoning parsers.** A card pins vLLM's parsers explicitly with
  `runtime.vllm_tool_call_parser` and `runtime.vllm_reasoning_parser`; there
  is no family fallback, because one family can span tool-call formats. A
  pinned tool parser adds `--enable-auto-tool-choice --tool-call-parser`, and
  tool requests run unstreamed so the caller receives the assembled call. A
  tool-calling card without a pinned parser is kept off vLLM at placement.
- **Speculative decoding.** `runtime.vllm_spec_method` (`mtp` for the
  checkpoint's own heads, or a draft-model method such as `dflash` with
  `vllm_spec_draft_repo`), `vllm_spec_num_tokens` and the draft revision
  become `--speculative-config`. Depths of 8 or more also pin
  `--max-num-batched-tokens`, so a vLLM default change cannot break the
  scheduler budget.

The runner waits up to 30 minutes for the server to become healthy. Per-token
logprobs, vLLM's own multi-GPU parallelism and multi-node serving are not
supported.

#### Lifecycle

vLLM runs its engine in a grandchild process (`VLLM::EngineCore`), and the
death signal reaches only the direct child. The runner starts `vllm serve` in
its own session and signals the whole group on teardown. At worker startup,
before the node advertises capacity, `sweep_orphaned_vllm_engines` kills any
engine core whose parent is init, matched by its process title and checked
again before the kill; each kill is logged. Without the sweep, a node that
crashed could come back with tens of gigabytes of GPU memory held by nothing
visible.

### ComfyUI (`comfy`)

The video engine runs a pinned ComfyUI checkout headless from its own managed
environment, because ComfyUI ships as a repository rather than a wheel and
needs a torch build matched to the GPU stack.

#### Provisioning

`COMFY_PIN` (a release commit) and `COMFY_TORCH_WHEELS` (exact torch wheels
per machine and lane, with SHA-256) live in `provisioning/manifest.py`. Two
lanes are recorded:

- **CUDA:** cu130 wheels from the PyTorch index for Linux x86_64 and aarch64
  (they need a 580-series or newer driver).
- **ROCm:** for Linux x86_64 AMD nodes, AMD's stable ROCm 10.0.0 channel:
  torch as a host wheel plus gfx1151 device packages, on top of the `rocm`
  runtime packages, which bundle the HIP runtime so the host needs only the
  amdgpu kernel driver. That channel publishes no digests, so each artifact
  was downloaded once and hashed. The build is compiled for one GPU
  architecture, so only the Strix Halo GPU (`COMFY_ROCM_PCI_DEVICE_IDS`) is
  offered the lane.

`install_comfy_on_demand` (`provisioning/comfy.py`) clones the checkout at the
pin, creates a virtual environment on the pinned interpreter, installs the
wheel set by hash, and resolves ComfyUI's own requirements against
constraints that keep that set in place. The install lands under
`SKULK_ENGINES_DIR/comfy/<pin>/<lane>-<wheel set digest>`, so a changed wheel
set provisions beside the old install rather than reusing an environment
built on other torch builds. It is built in staging and renamed into place,
needs 15 GiB free, and must see the GPU from the new interpreter; an install
that fails that check is removed, because startup wires any complete install
without checking it again. `skulk doctor --fix` installs through the same
path. An operator with a hand-built ComfyUI sets both `SKULK_COMFY_BIN` (its
interpreter) and `SKULK_COMFY_ROOT` (the checkout); a missing or half-set
override keeps the engine off with a loud conflict.

#### Runner

The runner keeps ComfyUI at arm's length (`worker/runner/comfy/`): a
subprocess on a loopback port, started with all custom nodes and API nodes
disabled so an operator's node packs cannot change what a card renders, with
Skulk's own input, output, temp and user directories, and with the staged
model exposed through an `extra_model_paths.yaml` rather than copied. Model
loading resolves the card's components and companions to the file names
ComfyUI lists, checks they exist at the right revision, and starts the
server; ComfyUI loads weights on the first prompt and keeps them resident.

Each render is one graph, submitted with a Skulk-minted prompt and client ID
so the WebSocket delivers only this render's progress and terminal events;
cancel goes through ComfyUI's jobs API and is checked on every event. Output
is the container ComfyUI saved, renamed for the worker, plus a JPEG of the
first frame. Renders go through the shared dispatch loop at width one with a
queue the loop holds: each render is acknowledged at once and waits its turn,
so the worker keeps planning and a cancel reaches a waiting render before it
reaches the server. A rejected graph fails that task and leaves the server up;
a dead server ends the runner and fails the renders still queued.

Per-lane launch flags (`comfy/runner.py::launch_flags`):

| Lane | Flags | Why |
|---|---|---|
| CUDA | `--disable-cuda-malloc` | On the async allocator a guided render aborted the server on its first step on GB10; PyTorch's own allocator renders it at no cost |
| CUDA, LTX-2.5 | adds `--fast-disk` | Disk-backed weight loading keeps offloaded weights from competing with GPU allocations on unified-memory hosts |
| ROCm | `--cache-ram <40% of host RAM>` | Keeps models resident without the text encoder and transformer evicting each other on each new prompt |
| ROCm, not LTX | `--bf16-vae` | The fp32 VAE decode of a 768p clip does not fit beside the transformer |
| ROCm, LTX-2.5 | `--use-split-cross-attention`, and no `--bf16-vae` | The default attention path lost prompt subjects in matched renders; forcing bf16 breaks the LTX audio VAE |
| ROCm, any weight file over 64 GiB | `--disable-mmap` | Memory-mapping that much through unified memory is very slow |

Teardown signals the whole process group, and at worker startup
`sweep_orphaned_comfy_servers` kills any init-parented server launched with
Skulk's user directory.

#### Trusted Comfy workflow extensions

Extra ComfyUI nodes for LTX-2.5 workflows come from issued Foxlight wheels
(`skulk_comfy_ltx`, `provisioning/comfy_extension.py`), never from candidate
bytes. Each wheel records its Comfy API revision, its upstream algorithm
revision and the features it implements (`res2s`, `retake`, `extend`, `dfr`,
`prompt_relay`, `union_control`, `motion_tracks`, `inpaint`). Its build
identity is the base identity plus `/extension@sha256:<payload>`.

A node with a compatible extension available keeps its installed base
advertised as installed. New LTX placements bind the offered extension build;
other families keep the base, and existing instances keep the build they
recorded. The worker installs the overlay through the same `InstallEngine`
task and verifies that exact payload before load. Before launch the archive,
package files and interpreter are verified; the child disables bytecode,
whitelists only the verified package (`--whitelist-custom-nodes
skulk_comfy_ltx`) and confines custom-node search to it. Readiness also
checks that the expected node schemas registered, and a failed probe tears
the process down before the runner reports ready. Opted-out nodes, or a node
that cannot reach the internet, may reuse a complete verified cache. Which feature enables which workflow is
on [Media](./media.md).

### Native image engine (`stable_diffusion_cpp`)

The native image engine is a Foxlight build of stable-diffusion.cpp served as
one resident, headless loopback server per instance, authenticated with a
random bearer token (`worker/runner/stable_diffusion_cpp/`). It serves image
**profiles**: cards whose immutable component files (diffusion model, text
encoders, VAE, tokenizer) are listed with their digests, and every component
is verified before load. Legacy image cards keep using the MLX image runner.

#### Provisioning and builds

`provisioning/stable_diffusion_cpp.py` lists `PUBLISHED_WHEELS` (the current
default per platform) and `RETAINED_WHEELS` (older builds kept so existing
placements can still be served), each with its source revision, archive and
payload digests, sizes (at most 3 GiB packed and 8 GiB expanded), GPU lane,
OS, architecture, compiled GPU targets and required CPU instructions. Wheels
exist for Metal (macOS arm64), CUDA (Linux x86_64 and aarch64, Windows), Vulkan
(Linux x86_64, Windows) and ROCm (Linux x86_64). There is no CPU lane.

A host is offered a wheel (`wheel_for_host`) only when its OS and architecture
match, the interpreter's standard platform tags accept the wheel's tag (which
rules out older glibc, musl and older macOS before anything downloads), the
host has the required CPU instructions, and no observed GPU contradicts the
compiled targets (CUDA compute capability against cubin and PTX targets, ROCm
`gfx` targets). An unknown architecture stays eligible for the native probe.
Each wheel also lists the hardware it was qualified on, but that list is
informational and never gates installation. An offer also needs exactly one
GPU on the node, because no device selector is qualified yet.

Installation verifies the archive, extracts it with a disk check (both sizes
plus 1 GiB), and records the payload; the probe verifies the executable and
bundled runtime bytes before running them and uses the managed library paths
rather than any inherited SDK paths. Each instance is stamped with its exact
build and waits for its own `InstallEngine` preparation, even if another
default is installed; preparing a retained build never changes the default
for new placements. A runner started before its install finished looks up
the exact installed package at load, without downloading.
`SKULK_STABLE_DIFFUSION_CPP_BIN` selects an operator binary, which must still
pass the probe and match its stamped identity.

The node advertises `NodeResources.native_image_families`: which model
families each measured build implements. A build from a known source inherits
that source's list (`native_image_source_families`); a custom backport can
report its own through `--skulk-probe`. Placement, the worker and the runner
all apply it, so a pre-FLUX.3 build stays eligible for older families but
never serves a FLUX.3 profile. Hardware qualification is not part of this
check.

#### Runner

Image work is serial with a queue of 8 (wider admission fails at once).
Previews and the final PNG, JPEG or WebP travel on the existing image chunks,
and the runner cancels and deletes its own native jobs. The native process
exits when its owner dies. Shutdown waits 30 seconds for a graceful exit,
then 15 seconds after a forced kill, and the supervisor allows 50 seconds for
this, longer than other engines, because large GPU contexts take time to
release. Teardown checks whether the process was already reaped before
signalling its old group.

Some components need preparation before the native loader can read them, and
the derived files go to a cache beside the engine with bounded reads, a disk
check, per-artifact locks and digests checked on reuse; the original download
is never changed: `flux3_diffusers` shards are copied into native tensor
names, and `modelopt_nvfp4` weights are expanded to BF16 (there is no FP4
kernel). Placement and the worker guard budget the effective precision, not
the compressed download.

Per-family load flags (`adapter.py`):

| Lane | Family | Flags | Why |
|---|---|---|---|
| CUDA, Vulkan, ROCm | Qwen Image 2.1 and Turbo | `--fa` | Full attention ran out of memory at the 2048 canvas on Vulkan and CUDA and failed kernel launches on ROCm |
| Vulkan | Qwen Image 2.1 and Turbo | 512-pixel VAE tiles, 25% overlap | Untiled 2K decode exceeded the device's single-buffer limit |
| Metal | SDXL | `--batched-cfg off` | Batched guidance produced blank output |
| Metal | SDXL, Z-Image Turbo | `--fa`, 512-pixel VAE tiles | Kept a 16 GiB Mac below memory warnings at default canvases |

On Metal the parameters stay on the verified GPU to avoid duplicate residency
in unified memory; CUDA, Vulkan and ROCm keep parameters offloaded to the CPU.
Image profiles, request handling and exact-instance image generation are on
[Media](./media.md); operator setup is in
[Native image models](../native-image-models.md).

### MLX video (`mlx_video`)

The Apple video engine runs LTX-2.5 through `skulk_mlx_video`, a Foxlight
wheel that bundles the pinned MLX pipeline source and all locked binary
dependencies (`provisioning/mlx_video.py`). A Mac with an Apple GPU, video
models enabled, `uv`, full participation and network access is offered the
newest published wheel; `InstallEngine` installs the exact stamped build into
an isolated runtime under `SKULK_ENGINES_DIR/mlx_video/<source>/<wheel>/<interpreter>`
(a new venv per interpreter, so a Python upgrade gets a fresh one). The
install checks the archive in bounded chunks, binds the installed code and
libraries to the original archive, checks interpreter isolation, and runs a
real Metal operation before resources advertise the engine. Each wheel lists
the advanced features its bytes implement (`audio_conditioning`, `retake`,
`extend`, `prompt_relay`), and requests are matched against the exact
installed build, not hardware qualification.

Each render runs as its own process group (`mlx_video/process.py`, started
with `-I -B`), with a bounded progress channel, parent-death cleanup and
cancellation through `utils/process_groups.py`. The child gets a cleaned
environment: inherited Python, dynamic-loader, Hugging Face and LTX tuning
variables are removed, and Hugging Face access is forced offline, so only the
card's selected local files load. Staged memory admission and the render
workflows are on [Media](./media.md).

### audio.cpp (`audio_cpp`)

The GGUF music engine is a supervised audio.cpp server
(`worker/runner/audio_cpp/`). It is not installed with Skulk: Foxlight wheels
built from a pinned source revision (`AUDIO_CPP_SOURCE_REVISION`, release
0.8.2) are prepared when a music model mounts (`provisioning/audio_cpp.py`):

| Package | Hosts |
|---|---|
| CPU (with Metal on macOS) | macOS arm64, Linux x86_64 and aarch64, Windows x86_64 |
| Vulkan | Linux x86_64, Windows x86_64 |
| CUDA | Linux x86_64 (SM 8.9), Linux aarch64 (SM 12.1, GB10), Windows x86_64 (SM 7.5 to 8.9) |

Each lane installs into its own cache and has its own variable
(`SKULK_AUDIO_CPP_BIN`, `SKULK_AUDIO_CPP_VULKAN_BIN`,
`SKULK_AUDIO_CPP_CUDA_BIN`), so preparing one cannot replace an executable
another lane is using. Preparation downloads the wheel, checks its digest,
extracts only the server, its two model specs and licenses into staging, and
records the wheel and member digests; offline revalidation rehashes against
those, never against a mutable receipt. Startup reuses a verified cache
without downloading. A CUDA package's compiled target must match exactly one
observed NVIDIA device of that class (`audio_cpp_cuda_hardware_matches`):
mixed vendors, unknown classes or several NVIDIA devices are refused, because
the server cannot yet be bound to one device. An operator binary can serve
any lane, ROCm included, when it passes the probe.

The server runs one generation at a time. On CPU it uses up to eight threads,
one fewer than the cores this process may use; accelerator lanes use one. It
is tied to the runner like llama-server (death signal on Linux, the parent
watchdog on macOS, a Job Object on Windows), and the runner rehashes and
probes the executable before every start. The mount flow, memory reserves and
the `/v1/music` jobs are on [Music and source separation](./music-and-separation.md).

### audio.cpp speech (`audio_cpp_speech`)

Speech on Linux and Windows AMD, Intel, NVIDIA and CPU nodes is also a
supervised audio.cpp server (`worker/runner/audio_cpp_speech/`), but it is a
second engine with its own package and pin, not a mode of the music engine. The
music server is built from release 0.8.2 with two music families and carried
patches; the speech server is built from release 0.9.7
(`AUDIO_CPP_SPEECH_SOURCE_REVISION`) with five speech families: Qwen3-TTS,
Fish Audio, Parakeet TDT, Canary and Voxtral Realtime. Keeping them apart
means a speech pin can move without requalifying music, and installing one
never replaces the other. This is the same split as `mlx` and `mlx_audio` on
the Macs.

| Package | Hosts built |
|---|---|
| `skulk-audio-cpp-speech-cpu` | Linux x86_64 and aarch64, Windows x86_64 (`win_amd64`) |
| `skulk-audio-cpp-speech-vulkan` | Linux x86_64, Windows x86_64 (`win_amd64`) |
| `skulk-audio-cpp-speech-cuda` | Linux x86_64 and Windows x86_64 (SM 7.5, 8.0, 8.6, 8.9, 12.0), Linux aarch64 (SM 12.1, GB10) |

`packaging/skulk-audio-cpp-speech/pin.json` is the one build input, and the
`audio-cpp-speech-engine-wheel` workflow builds the wheels and promotes exact
earlier bytes. `provisioning/audio_cpp_speech.py` lists a wheel, with its
executable's digest, only after those bytes have run the models on the
hardware they are built for. A node with a listed wheel for a lane it can
drive offers that lane on demand, and the worker installs it with the model
(`InstallEngine`), the way the video and vLLM engines install. Listed today:
the CPU wheels for Linux (`x86_64`, `aarch64`) and Windows (`win_amd64`), the
Vulkan wheels for Linux and Windows (`x86_64`), the CUDA wheel for Linux
`aarch64` (GB10), and the CUDA wheels for Linux and Windows `x86_64`, which
carry code for compute capabilities 7.5, 8.0, 8.6, 8.9 and 12.0. An NVIDIA GPU
of another generation serves speech on the CPU lane. On any platform an operator
can name a server with `SKULK_AUDIO_CPP_SPEECH_BIN`, or
`SKULK_AUDIO_CPP_SPEECH_VULKAN_BIN` or `SKULK_AUDIO_CPP_SPEECH_CUDA_BIN` for
one lane.

A wheel is offered only to a host that can run it: its platform tag
(`manylinux_2_35` on Linux, so glibc 2.35 or newer and never musl, or
`win_amd64` on Windows) must be among the tags the host's Python reports, the
same check an installer makes. Skulk unpacks the wheel itself, so it makes that
check before offering the lane. On Windows the CUDA wheel bundles the non-driver
CUDA runtime and cuBLAS DLLs (`cudart64_12.dll`, `cublas64_12.dll`,
`cublasLt64_12.dll`) under `lib/`; on Linux the CUDA server gets NVIDIA's CUDA
runtime, cuBLAS and NCCL libraries from the host toolkit or from Skulk's CUDA
llama.cpp engine (from Skulk's Python environment, or, on a read-only install,
from the copy of that engine installed for the user).

A server is advertised when it reports the pinned revision, enumerates the
lane's device, and has the five pinned model specs beside it. Its build
identity is `audio.cpp-speech@sha256:` followed by the executable's digest;
placement stamps that on the shard, and the runner starts only that build.

The runner is a subclass of the shared speech shell, so the task loop, chunk
shapes, cancellation and realtime frame sequencing are the same code the MLX
speech runner uses. What is particular to this engine:

- **One resident model.** The server is configured with one loaded model. A
  synthesis model has one entry, in streaming mode when its card streams,
  and a complete response is the same stream collected. A transcription
  model has a whole-file entry and, when its card streams, a second
  streaming entry for `stream=true` and realtime; the server swaps them on
  demand. Memory admission therefore counts one copy of the weights plus a
  2 GiB working reserve.
- **Flush silence.** A streaming transcriber writes each word a moment after
  hearing it. Two seconds of silence follow the last audio of a streamed or
  realtime transcription, because without it Voxtral Realtime was measured
  to lose its last one or two words.
- **WAV at the boundary.** The server reads and writes WAV and PCM.
  `codec.py` converts everything else (uploads, the bundled MP3 reference
  voices, MP3, FLAC, Ogg and Opus responses) through ffmpeg.
- **Live transcription on one connection.** Realtime audio is written to the
  request body while text deltas are read from the response
  (`client.LiveTranscription`), over a plain socket.
- **Cancellation.** A streamed request is cancelled by dropping its
  connection. A blocking request cannot be stopped inside the server, so
  cancelling one restarts the server.
- **No translation.** A translation request is refused with its reason.
- **The file names its family.** The server must be told which audio.cpp
  model family a file is. The runner reads that from the GGUF header
  (`audiocpp.model_spec.family`); a card's `family` is Skulk's own word for
  a model line and is not used for this.

### Native ACE-Step and Demucs (`ace_step`, `demucs`)

These two engines run model code Skulk does not import: each is a fixed
Foxlight package carrying a standalone Python 3.12.13 interpreter and a
hash-locked set of dependencies, built reproducibly from pinned adapter and
upstream sources and listed in `provisioning/ace_step_inventory.py` and
`demucs_inventory.py`. ACE-Step has CPU packages for macOS arm64, Linux
x86_64 and aarch64, and Windows x86_64 (the macOS one also provides Metal),
CUDA packages for Linux x86_64 and aarch64 and Windows x86_64, and a ROCm
package for Linux x86_64. Demucs has CPU packages for the same four platforms,
with Metal on macOS.

Preparation (`AceStepRuntimeManager`, `DemucsRuntimeManager`, sharing
`NativeRuntimeManager`) verifies every cached byte, installs into a stable
generation under `SKULK_ENGINES_DIR/ace-step` or `/demucs`, runs a
weights-free probe of the actual device, and only then publishes the lane in
`engine_builds`. Package availability alone is never readiness. The native
process runs isolated (`-I -B`, no bytecode) in its own session and inherits
the worker's file fences, so nothing it holds is released or cleaned up until
its whole process group has exited; ACE-Step adds a detached custody guardian
that keeps those fences even if Skulk dies first. Both use the dispatch loop at width one with a queue of four.
Their phase memory budgets, workspaces, recovery and jobs are on
[Music and source separation](./music-and-separation.md).

### Test video engine (`test_video`)

`SKULK_TEST_VIDEO_ENGINE=1` advertises `test_video` and `test_video-cpu`. The
engine serves only the `foxlight/test-video` card, whose TOML ships beside the
engine because the registry can never supply it; at startup the worker writes
a stand-in model directory and registers the card as a custom card so it
places without a download. A render walks every real stage (request
resolution against the card, progress frames, a terminal manifest, media
transfer) and writes a seeded synthetic clip: MJPEG frames and a stereo PCM
tone in a minimal MP4, plus a JPEG thumbnail. The same seed gives the same
bytes, cancellation between steps leaves nothing behind, and
`SKULK_TEST_VIDEO_STEP_SECONDS` slows a render so cancel and progress paths
can be watched. A multi-node fleet needs the card on any node that may become
master. It is a test instrument; never enable it on a production node.

### NVIDIA nodes

NVIDIA GPUs join through the same engines as any other GPU: the facts probe
detects the GPU and derives CUDA lanes, `SKULK_LLAMA_CPP_BACKENDS=cuda` stays
available as an override, and the installed build is cross-checked so a
CPU-only wheel cannot pose as a GPU node. Telemetry comes from a passive NVML
collector (`nvidia-ml-py` is a hard dependency on Linux and Windows) that
fills the same accelerator profile as the Apple and AMD collectors.
`deployment/cuda/install-deps.sh` takes a machine with the NVIDIA driver to a
serving node. Operator steps are in [NVIDIA / CUDA nodes](../nvidia-cuda-nodes.md),
[AMD / Strix Halo nodes](../amd-strix-halo-nodes.md) and
[Windows nodes](../windows-nodes.md); GPU detection itself is on
[Node facts](./node-facts.md).

### Advancing an engine pin

Every engine is pinned to exact bytes in code: `LLAMA_SERVER_PIN`,
`COMFY_PIN` and `COMFY_TORCH_WHEELS` in `provisioning/manifest.py`;
`PUBLISHED_RECIPES` (from `vllm_manifest.json`); the published wheel lists in
`stable_diffusion_cpp.py`, `mlx_video.py`, `comfy_extension.py`,
`audio_cpp.py` and `audio_cpp_speech.py`; and the fixed ACE-Step and Demucs
inventories. Pins advance
only deliberately, because an upstream change (a server flag default, an RPC
protocol, a kernel) otherwise arrives as a silent behavior change.

The reference holds the checklist,
[Engine pin advancement](../architecture-reference.md#engine-pin-advancement-deliberate-never-automatic).
In outline: for llama-server, bump the pin and re-record every artifact
digest, revisit `LLAMA_SERVER_CUDA_MIN_REVISION`, bump both engine wheel
versions and rebuild and publish the Vulkan wheel and both CUDA wheels
together (with the CUDA pod image from the same tag), qualify on a clean
NVIDIA target and the fleet, and read upstream's notes for server and flag
changes. For Comfy, re-record the wheel digests (downloading AMD's, which have
none published), advance the `rocm` runtime packages with torch, provision a
fresh install on each lane and rerun the video battery; the old install stays
beside the new one until an operator prunes `SKULK_ENGINES_DIR/comfy/`.

Foxlight wheels are published append-only: a published filename never gets
new bytes, so an older build stays installable for the placements that name
it, and a changed package needs a new version.

## Where the code is

| Module | What it does |
|---|---|
| `shared/backends.py` | Engine and lane vocabulary, platform gates, multi-node engines, `resolve_node_backend`, install notices and failure markers |
| `facts/derive.py` | Turns node facts into advertised and on-demand backend tags, with conflicts |
| `facts/inventory.py` | Engine build identities per tag (`engine_build_inventory`) |
| `facts/__init__.py` | Reuses cached vLLM and native image installs; gathers installable builds |
| `provisioning/manifest.py` | llama-server and Comfy pins, artifacts and wheel sets |
| `provisioning/llama_server.py` | Managed llama-server: wheels, user CUDA install, tarballs, `ensure_llama_server` |
| `provisioning/vllm_runtime.py`, `vllm_manifest.json` | vLLM recipe selection, first-use install, runtime resolution |
| `provisioning/comfy.py` | Managed ComfyUI install and on-demand gates |
| `provisioning/comfy_extension.py` | Issued Comfy extension wheels, verification, identities |
| `provisioning/stable_diffusion_cpp.py` | Native image wheels, host matching, install, probe, families |
| `provisioning/mlx_video.py` | MLX video wheels, isolated runtime, probe |
| `provisioning/audio_cpp.py` | audio.cpp wheels per lane, preparation, cache verification |
| `provisioning/audio_cpp_speech.py` | audio.cpp speech pin, wheels per lane, install, cache verification, install eligibility |
| `provisioning/ace_step_*.py`, `demucs_*.py`, `native_runtime_manager.py` | Native audio package inventories, caches and preparation lifetime |
| `provisioning/native_install_process.py` | Supervised native install commands |
| `worker/runner/bootstrap.py` | Picks the runner for a shard's engine |
| `worker/runner/llm_inference/`, `image_models/`, `embeddings/`, `speech/` | MLX text and vision, MLX images, Transformers embeddings, mlx-audio speech |
| `worker/engines/mlx/` | MLX model loading, sharding, cache backends |
| `worker/runner/llama_cpp/runner.py` | In-process llama.cpp |
| `worker/runner/llama_server/` | llama-server runner, slots and reservations, embeddings server |
| `worker/runner/rpc_donor/runner.py` | RPC memory donor |
| `worker/runner/vllm/` | vLLM runner and orphan sweep |
| `worker/runner/audio_cpp_speech/` | audio.cpp speech runner, server supervision, HTTP and live transcription client, audio conversion |
| `worker/runner/comfy/` | ComfyUI server, graphs, launch flags, orphan sweep |
| `worker/runner/stable_diffusion_cpp/` | Native image server, adapter flags, packed-weight preparation |
| `worker/runner/mlx_video/` | Native video runner and process supervision |
| `worker/runner/audio_cpp/` | audio.cpp server and the macOS parent watchdog |
| `worker/runner/ace_step/`, `worker/runner/demucs/` | Native music and separation runners |
| `worker/runner/test_video/` | Test video engine and its stand-in card |
| `worker/main.py` | `InstallEngine` jobs and native preparation handling |
| `worker/plan.py` | Plans `InstallEngine` beside a download |

## What it stores

| What | Where | Owner |
|---|---|---|
| Managed llama-server builds | `SKULK_ENGINES_DIR/llama-server/<pin>/<variant>` | Startup provisioning |
| User-installed CUDA engine wheel | Per-pin directory under `SKULK_ENGINES_DIR` | Startup provisioning |
| vLLM runtimes | `SKULK_ENGINES_DIR/vllm/<version>/<variant>-<arch>-<recipe>`, with `provisioned.json` | Worker install job |
| ComfyUI installs | `SKULK_ENGINES_DIR/comfy/<pin>/<lane>-<wheel set>`, with `provisioned.json` | Worker install job |
| Native image packages and derived weight caches | `SKULK_ENGINES_DIR/stable_diffusion_cpp/...` | Worker install job, runner |
| MLX video runtimes | `SKULK_ENGINES_DIR/mlx_video/<source>/<wheel>/<interpreter>` | Worker install job |
| audio.cpp packages, one per lane | Under `SKULK_ENGINES_DIR`, with recorded digests | Preparation on mount |
| ACE-Step and Demucs generations | `SKULK_ENGINES_DIR/ace-step`, `SKULK_ENGINES_DIR/demucs` | Worker's native runtime managers |
| Advertised tags, on-demand tags, builds, installable builds, image families, slot settings | `NodeResources` on telemetry | Worker, from node facts |
| Stamped backend, build and settings per shard | `State.instances` | Master, at placement |
| Install jobs in progress | `Worker._engine_install_jobs`, in memory | Worker |
| Resolved engine binary paths | Process environment (`SKULK_*_BIN`) | Startup and install jobs |

## How it connects

- **Telemetry out:** `NodeResources.backends`, `on_demand_backends`,
  `engine_builds`, `installable_engine_builds`, `native_image_families`,
  `llama_server_settings`, `engine_memory_settings`, `capability_conflicts`.
  See [Node facts](./node-facts.md).
- **Tasks:** `InstallEngine`, planned by the worker beside `DownloadModel`;
  `LoadModel` waits for it. See [Workers and runners](./workers-and-runners.md).
- **Commands and events:** `PrepareAudioCpp`, `PrepareAceStep`,
  `PrepareDemucs` and their `*PreparationRequested` and `*PreparationCompleted`
  events. See [Media](./media.md) and [State and events](./state-and-events.md).
- **Failure codes:** `engine_install_failed`, and the `engine-not-installed`
  and `engine-unknown` runner markers, which make the worker give the
  instance up rather than relaunch.
- **Endpoints:** `GET /instance/previews` and the `POST /place_instance` dry
  run carry the `engine_install` notice; `GET /v1/models` projects image
  structure and video capability; `skulk doctor` reports and installs
  engines. See the [API guide](../api-guide.md).
- **Other parts:** [Placement and memory](./placement-and-memory.md) chooses
  the engine and stamps it; [Add-on engines](./add-on-engines.md) adds engines
  outside this list; [Model catalog](./model-catalog.md) holds the card fields
  engines read; [Text inference](./text-inference.md) and [Media](./media.md)
  cover what each engine is asked to do.

## Rules it keeps

- **Every engine is pinned to exact bytes.** Upstream changes reach a node
  only when a pin is advanced on purpose and re-qualified, never because
  upstream moved.
- **An explicit operator binary always wins, and a broken one stays loud.**
  Skulk never hides a misconfigured override behind a managed build, because
  that would mask the operator's mistake.
- **A node never promises an engine it cannot install.** On-demand tags are
  advertised only when every gate holds and a published build fits the host.
- **A placement keeps the build it was admitted for.** The stamped build is
  checked again by the runner; a newer default never moves an existing
  instance, and a missing build fails rather than substituting another.
- **Compatibility comes from technical requirements, not test lists.** OS,
  ABI, CPU instructions, compiled GPU targets and implemented model families
  decide eligibility; the hardware a build was qualified on is recorded, never
  enforced.
- **A half-finished install is never used.** Every installer builds in
  staging and renames into place, and checks the GPU before keeping a GPU
  environment.
- **No engine server outlives its runner.** Death signals, watchdogs, Job
  Objects, process groups and startup sweeps cover each way one could be left
  holding GPU memory.
- **Platform limits live in code, not on cards.** A runner's current gaps are
  subtracted in `platform_compatible_backends`, so cards keep describing the
  model.

## Limits

- **Single node, except MLX and llama-server.** vLLM runs on one GPU with
  tensor parallelism 1; Comfy, MLX video, native image and the audio engines
  run on one host.
- **Some lanes need an operator build:** ROCm for llama-server and audio.cpp
  has no managed package; the in-process `llama_cpp` engine needs a GPU build
  of `llama-cpp-python` built on the node.
- **The native image engine needs exactly one GPU** on the node and has no
  CPU lane; audio.cpp CUDA refuses hosts with several NVIDIA GPUs or mixed
  vendors.
- **The Comfy ROCm lane covers only the Strix Halo GPU**, the one its torch
  wheels are built for.
- **vLLM:** no per-token logprobs, no multi-GPU or multi-node serving, and
  windows capped at 32,768 tokens.
- **Old installs are not pruned.** Advancing a pin installs beside the old
  build; operators remove superseded directories under `SKULK_ENGINES_DIR`.
- **Knobs worth knowing:** `SKULK_NO_ENGINE_AUTOPROVISION`,
  `SKULK_LLAMA_SERVER_BIN`, `SKULK_LLAMA_SERVER_BACKENDS`,
  `SKULK_LLAMA_SERVER_PARALLEL`, `SKULK_LLAMA_SERVER_FORCE_NO_SPEC`,
  `SKULK_RPC_SERVER_BIN`, `SKULK_LLAMA_CPP_BACKENDS`,
  `SKULK_LLAMA_CPP_FLASH_ATTN`, `SKULK_VLLM_BIN`, `SKULK_VLLM_BACKENDS`,
  `SKULK_VLLM_MAX_CONCURRENT_REQUESTS`, `SKULK_VLLM_GPU_MEMORY_UTILIZATION`,
  `SKULK_COMFY_BIN`, `SKULK_COMFY_ROOT`, `SKULK_COMFY_BACKENDS`,
  `SKULK_STABLE_DIFFUSION_CPP_BIN`, `SKULK_AUDIO_CPP_BIN` and its lane
  variants, `SKULK_ENABLE_VIDEO_MODELS`, `SKULK_TEST_VIDEO_ENGINE`,
  `SKULK_ENGINE_BUILDS`, `SKULK_KV_CACHE_BACKEND` and
  `inference.kv_cache_backend`. The full list is in the
  [reference](../architecture-reference.md#configuration-knobs).
