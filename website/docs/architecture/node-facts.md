---
id: node-facts
title: Node facts, the doctor and installation
---

<!-- Copyright 2025 Foxlight Foundation -->

Getting a machine to serve should not require anyone to describe the machine
to Skulk. This part is how a node works out what it has (GPUs, engines,
dependencies), turns that into the capability it advertises to the cluster,
says loudly when something is wrong, checks and repairs its own environment
with `skulk doctor`, and gets installed in the first place. One principle runs
through all of it: **detection creates capability, configuration overrides
it, and disagreement between the two is always loud.**

## How it works

Four pieces build on the same facts, in order. Detection derives what the
node advertises; the doctor makes the same contract something an operator can
run; managed provisioning supplies the engine binaries detection expects; and
the installers compose all of it into one step.

```mermaid
flowchart LR
  Probe["Probe pass<br/><sub>facts/probe.py</sub>"] --> Facts["NodeFacts<br/><sub>one snapshot per process</sub>"]
  Facts --> Derive["derive_node_backends<br/><sub>pure function</sub>"]
  Derive --> Tags["Backend tags"]
  Derive --> Conflicts["CapabilityConflicts"]
  Tags --> Res["NodeResources<br/><sub>on TELEMETRY</sub>"]
  Conflicts --> Res
  Res --> Health["nodeHealth on GET /state,<br/>dashboard badges"]
  Facts --> Doctor["skulk doctor<br/><sub>check registry</sub>"]
```

### Gathering the facts

`gather_node_facts` (`facts/probe.py`) produces one typed `NodeFacts` record
(`shared/types/node_facts.py`) with three strictly separate kinds of content:

- **Hardware observed.** Every GPU the node can see, across vendors, each as a
  `GpuDeviceFact` that records how it was found (`detection_source`):
  - `nvml`: full NVIDIA detection through `nvidia-ml-py`, with name, VRAM and
    compute capability;
  - `nvidia_device_node`: an NVIDIA device is visibly present (the driver's
    proc node, a `/dev/nvidia*` node, or `nvidia-smi -L` actually listing a
    GPU) but NVML cannot read it, so only presence is known. `nvidia-smi`
    merely being on the path does not count, because CUDA toolkit images and
    CPU development machines carry it without a GPU;
  - `amdgpu_sysfs`: AMD devices from `/sys/class/drm`, with PCI IDs and the
    `gfx` ISA target read from the KFD topology;
  - `intel_drm_sysfs`: Intel devices from the same sysfs tree, with no memory
    figure inferred;
  - `dxgi`: Windows adapters of every vendor through `dxgi.dll`, merged with
    NVML's NVIDIA readings;
  - `apple_platform`: implied by running on macOS, named after the observed
    chip when macOS reports it.
- **Software observed.** Which dependencies import (`pynvml`, `llama_cpp` and
  whether its build supports GPU offload, `mlx_audio`), and the state of every
  configured engine binary (`EngineBinaryFact`: not configured, usable,
  missing, or not executable). A configured `llama-server` is asked what it
  can drive with `--list-devices` (`probe_llama_server_devices`); native
  image, audio.cpp and MLX video binaries run their own probes.
- **Configuration declared.** The serving-relevant `SKULK_*` declarations,
  verbatim: `SKULK_LLAMA_CPP_BACKENDS`, `SKULK_LLAMA_SERVER_BACKENDS`,
  `SKULK_VLLM_BACKENDS`, `SKULK_COMFY_BACKENDS`, `SKULK_AUDIO_CPP_BACKENDS`,
  and the binary paths.

Every source is passive and safe to fail: a source that errors yields "not
observed", never an exception and never an invented value. Every effect is
injectable, so a complete record can be built in tests without hardware.

The snapshot is gathered once per process and cached (`facts/__init__.py`:
`current_node_facts`), and every consumer reads it: backend advertisement,
`NodeResources`, node health and the doctor. One snapshot means they cannot
disagree. As with any import-time capability, installing a dependency or
changing an environment variable needs a restart to notice. The few places
that change the node's engines on purpose re-gather it with
`refresh_node_facts`: startup after wiring a managed engine, the worker after
an on-demand engine install, an audio.cpp, ACE-Step or Demucs preparation, or
an engine package change, and `skulk doctor`. A runner is a separate process
with its own snapshot, which is why a runner looks its engine up on disk
rather than trusting what it inherited.

Before the snapshot is stored, `_with_install_eligibility` adds what the node
could install on demand (Comfy variants, vLLM recipes, native image and MLX
video builds, add-on engine packages from the package list it last verified)
and reuses an already completed vLLM runtime or cached native image package.
This reads the host (git, uv, the video switch) and never downloads. Which
engines are offered this way is described on [Built-in engines](./engines.md)
and [Add-on engines](./add-on-engines.md).

### Deriving backends and conflicts

`derive_node_backends` (`facts/derive.py`) is a pure function from one
`NodeFacts` to a `BackendDerivation`: the backend tags the node advertises,
the subset that installs on demand, informational notes, and
`CapabilityConflict` entries. Purity is the point: the whole capability
pipeline is tested with synthetic facts.

Each engine follows the same precedence, most authoritative first:

1. **The operator's declaration** (`SKULK_*_BACKENDS`). It wins even when it
   claims hardware the node cannot see; the disagreement is reported, not
   overruled. One exception: a declared GPU backend for the in-process
   `llama_cpp` binding is dropped to CPU when the installed build positively
   reports no GPU offload, because honoring it would run GPU-placed work on
   the CPU (typically a CPU-only wheel that replaced a source-built one).
2. **The engine's own report.** For `llama-server`, the `--list-devices`
   answer is ground truth for what this build can drive here. An answer with
   no GPU devices is a CPU-only build's truth and does not fall through. A
   probe that crashes or times out disables the engine with a conflict; only
   an old build that rejects the flag (`unsupported`) falls through. For
   `llama-server`, `SKULK_LLAMA_CPP_BACKENDS` is consulted only when the probe
   gave no answer, since it describes the in-process binding's build, not
   this binary.
3. **Hardware vendor inference.** An NVIDIA device implies `cuda`; an AMD
   device implies `vulkan` for llama-server and `rocm` for vLLM.
4. **A CPU floor**, only when nothing above yields a GPU backend.

A macOS `llama-server` is the special case: it advertises exactly
`llama_server-metal`, and only when its device probe reports a Metal device.
That lane serves embedding cards only, because MLX owns chat on the Apple GPU
(see [Built-in engines](./engines.md)). A Mac always advertises `mlx` and
`mlx-metal`, plus `mlx_audio` and `mlx_audio-metal` when `mlx_audio` imports.

Disagreements never resolve silently. Wherever observation and declaration
conflict, or the derived result leaves visible hardware unused, derivation
emits a `CapabilityConflict` with a stable code, a message carrying the
concrete observed and declared values, and a remediation. The message is
composed on the node that owns the facts, because only it knows its own paths
and environment. There are four codes:

| Code | When | Severity |
|---|---|---|
| `gpu_serving_disabled` | An NVIDIA or AMD GPU is visible but an engine, or every installed engine, would serve on CPU at a fraction of hardware speed | error |
| `gpu_detection_degraded` | An NVIDIA device is present but NVML cannot read it (`nvidia-ml-py` missing, or a driver and library mismatch), so VRAM-derived behavior such as served-context sizing degrades | warning |
| `invalid_engine_binary` | An engine binary override points at a missing or non-executable path, a `llama-server` fails its device probe, an RPC donor override is unusable, or a native image engine fails verification | warning |
| `backend_override_conflict` | A declaration claims a GPU backend the observed hardware cannot drive, or a GPU `llama_cpp` declaration meets a CPU-only build | warning |

`CONFLICT_ERROR_CODES` in `shared/types/node_facts.py` is the single source of
truth for which codes are errors, shared by logging and node health. Apple
GPUs never trigger `gpu_serving_disabled`, because on macOS MLX owns the GPU.
An engine that installs on demand does not count as a GPU engine for this
check, so it cannot hide a GPU node whose installed engines all run on CPU.

When a snapshot is taken, the node logs one summary line (platform, GPUs,
backends, engines that install on first use) and every note and conflict,
errors at error level. This is the surface that exists even on a headless
node. The conflicts then ride `NodeResources.capability_conflicts` over the
`TELEMETRY` topic; `api/node_health.py` maps each one-to-one onto a
`nodeHealth` reason in `GET /state`, and the dashboard shows it as a badge on
the node in the topology view. A misconfigured node is therefore visible from
any node in the cluster, not only in its own log.

`NodeResources.gather` (`shared/types/profiling.py`) reads the same snapshot
for the rest of what a node advertises about itself: the installed and
on-demand backends, the exact build of each engine (`engine_build_inventory`,
see [Built-in engines](./engines.md)), installable builds, and **hardware
classes** (`hardware_class_inventory`): open identifiers such as
`platform:linux`, `nvidia:sm-8.9`, `amd:gfx1151`, `amd:pci-1002-1586`,
`apple:apple-gpu` and the observed chip class such as `apple:apple-m4`.
Package eligibility and qualification records use these classes; they record
what was tested and never become a list of permitted hardware.
`shared/backends.py::probe_node_backends` is a thin delegate over the cached
snapshot; nothing probes on its own.

### The node doctor

`skulk doctor` (`doctor/cli.py`, dispatched from `main.py` before any node
starts) makes the environment contract something an operator can run. It
re-gathers the facts and runs every check in `REGISTRY` (`doctor/checks.py`)
against them. Each check is a function over the facts plus a few injected
system probes, and yields `CheckResult` verdicts: `ok`, `degraded` (serving
works below the hardware's capability or with less visibility) or `fail`.
Every non-OK verdict states its consequence for serving and the exact
remediation, and says whether `--fix` can apply it. A check that crashes
becomes a `fail` verdict naming the check, because a doctor that dies on the
machines it exists for is useless.

The checks today: engine availability, the ComfyUI video engine, add-on
engines, capability conflicts, model storage (warns under 10 GB free, fails at
2 GB or less), installed model-card records, dashboard assets, the Hugging
Face token on the node that downloads, and vLLM build prerequisites (a C++
compiler and Python headers).

- `skulk doctor --fix` first runs every check's safe, idempotent remediation,
  then re-gathers the facts and audits again. The remediations: provision the
  pinned `llama-server` on Linux or Windows when no engine is usable, install
  ComfyUI on a node that could install it on demand, install `nvidia-ml-py`
  when its absence degrades detection, create the models directory, and
  switch new launches away from an unusable add-on engine build to another
  intact build already on disk (it deletes nothing). A failing remediation is
  reported and the rest still run.
- `skulk doctor --json` prints the fixes and results as JSON.
- The exit code is 0 when everything is OK, 2 when only degraded verdicts
  remain, and 1 when any fail remains.

The same checks also run inside `GET /v1/diagnostics/node`, off the event
loop, so a node's doctor verdicts are visible remotely (see
[Diagnostics](./diagnostics.md)). That is why every check must stay cheap and
never hash model or engine files.

The user-facing page [Node doctor](../node-doctor.md) is generated from the
registry's `docs` text by `scripts/generate_doctor_docs.py`, so the docs and
the checks cannot drift apart. Rerun the script after changing the registry.

### Managed engine provisioning, seen from the node

Skulk manages engine binaries the way it manages models: pinned known-good
builds with recorded SHA-256 checksums, downloaded on demand and verified
before use, so a new user never builds llama.cpp. From the node's point of
view this happens in three places:

1. **At startup.** Before the worker starts, a node that fully participates
   (not `--no-worker` or `SKULK_NODE_PARTICIPATION=management`) reuses a
   verified cached audio.cpp package, then calls `ensure_llama_server` and
   `ensure_comfy` with the current facts (`main.py`). If either wired an
   engine, the facts are re-gathered so the advertised backends include it.
   `ensure_llama_server` is the only startup step that may download; ComfyUI
   is only wired if already on disk.
2. **On first use.** Large engines (Comfy, vLLM, MLX video, the native image
   engine) are advertised as installable and installed by the worker when a
   model that needs them lands on the node.
3. **Before a mount.** audio.cpp, ACE-Step and Demucs are prepared by an
   explicit command when a music or separation model mounts.

The full mechanics of each path (the `llama-server` source order, engine
wheels on `wheels.foxlight.ai`, tarball variants, the install gates and the
build identities) are on
[Built-in engines: How a node comes to offer an engine](./engines.md#how-a-node-comes-to-offer-an-engine)
and its `llama-server` provisioning section. The node-level rules that matter
here:

- **An explicit override always wins**, and an invalid one is never masked by
  a managed binary. It stays a loud `invalid_engine_binary` conflict, because
  quietly substituting another binary would hide the configuration error.
- **The managed binary path is exported as `SKULK_LLAMA_SERVER_BIN`** for the
  process, so runners and the facts probe see one consistent path, and the
  probe then validates it like any other binary.
- **An NVIDIA node completes its own CUDA lane.** With no usable CUDA wheel,
  provisioning installs the Foxlight CUDA wheel on demand (or, for a runtime
  that cannot write its own environment, installs it for the running user).
  Only if that fails does the node fall back to Vulkan. This matters in GPU
  cloud containers, whose compute-only driver stacks cannot initialize
  Vulkan. The aarch64 CUDA wheel targets exactly compute capability 12.1
  (GB10), so another ARM64 NVIDIA system keeps the verified Vulkan fallback
  instead of failing at model load.
- **The Vulkan wheel bundles the Khronos loader.** The GPU driver's ICD is the
  one operating-system prerequisite.
- **Apple Silicon takes the upstream Metal build**, which embeds its shaders
  and loads its libraries from beside the binary, so it runs on a stock Mac
  and inside the packaged app's bundled interpreter. It is admitted against
  unified memory. Intel Macs provision nothing.
- **Windows takes the upstream `.zip` builds**: CUDA with its `cudart`
  runtime on NVIDIA, Vulkan on AMD and Intel (integrated GPUs included), CPU
  otherwise, checking each GPU build with `--list-devices` and falling down
  the chain when a driver cannot initialize a device.
- **Failure never blocks startup.** Without a network, provisioning logs a
  warning, wires any build already on disk, and the node starts without what
  it could not get. `SKULK_NO_ENGINE_AUTOPROVISION=1` opts a node out.
- **Supervised startup keeps installed engine wheels.** They live outside the
  locked dependency set, so the startup wrapper syncs with `uv sync --inexact`
  when one is installed (see below).

**Windows GPU readings.** Windows has no sysfs, so detection and live
telemetry combine NVML for NVIDIA with passive sources
(`utils/info_gatherer/windows_gpu.py` and `_dxgi_windows.py`): DXGI
(`IDXGIAdapter3::QueryVideoMemoryInfo`) for adapters and memory budgets;
WDDM performance counters through `pdh.dll` for dedicated memory use, engine
utilization and, through the Energy Meter counters, unified-memory power;
Intel Level Zero Sysman (`ze_loader.dll`) for Intel temperature and discrete
card power; and the AMD Display Library (`atiadlxx.dll`) for Radeon and Ryzen
temperature and power. A discrete card has a nonzero WDDM `NON_LOCAL` budget
(host memory mapped across PCIe); an integrated GPU shares host memory, has a
zero `NON_LOCAL` budget, and is admitted against live system RAM. How engine
servers are tied to their runner's lifetime on Windows (a Job Object and a
`SYNCHRONIZE` handle, since Windows has no parent-death signal) is on
[Workers and runners](./workers-and-runners.md).

### Packaged apps and the source installer

**Packaged apps** are the recommended desktop distribution. They are built
outside this repository from one reviewed Skulk commit, frozen with its
dashboard, dependencies and native components:

- On Apple Silicon, a signed and notarized app owns that embedded runtime
  behind one macOS application identity.
- On Ubuntu and Debian, the `skulk` meta-package depends on exactly the same
  release of `skulk-desktop` and `skulk-runtime`. `skulk-runtime` also
  supplies the systemd user unit and can be installed alone on a headless
  node.

This keeps the interface, controller and runtime on one version boundary.
Homebrew (the macOS cask) and APT are the update paths; see
[Install Skulk](../install.md). This repository supplies what freezing needs:
a `pyinstaller40` entry point (`src/skulk/_pyinstaller/`) whose hooks carry
the data files and helper sources a frozen build must include.

**`install.sh`** is the source-based path from a fresh macOS or Linux machine
to a working node:

```bash
curl -fsSL https://raw.githubusercontent.com/Foxlight-Foundation/Skulk/main/install.sh | bash
```

It installs the stable branch (`main`) by default, whichever docs channel you
read. `--ref dev` (after `bash -s --`) installs the development branch that
the `/next/` docs describe; `--dir` changes the location (default `~/skulk`).

It is deliberately thin. In order, it:

1. Fetches prerequisites: git and curl, a C toolchain (the Rust networking
   bindings compile from source), Rust through rustup, and uv. On a Linux GPU
   host without the Vulkan loader it installs `libvulkan1`.
2. Clones or updates the checkout, restoring the dashboard's
   `package-lock.json` first so a rewritten lock file cannot block an update.
   It refuses a network filesystem (NFS, SMB and similar break uv's
   installer) unless `SKULK_INSTALL_ALLOW_NETWORK_FS=1`.
3. Upgrades uv to the project's minimum if needed, and runs `uv sync`.
4. On Linux NVIDIA, installs the CUDA `llama-server` engine wheel for the
   checked-out pin (falling back to the Vulkan wheel, then to the tarball
   that Skulk provisions itself); on Linux AMD, the Vulkan wheel.
5. Builds the dashboard with the Node.js runtime pinned in Skulk's uv
   environment (`scripts/run_bundled_npm.py`), falling back to a system
   Node.js. `--headless` is the explicit opt-out for an API-only node.
6. With `--with-vllm` on a Linux GPU node, prepares the pinned managed vLLM
   runtime now (several GB) instead of on first use.
7. Writes a bootstrap `skulk.yaml` with a local model store if none exists;
   an existing one is never touched.
8. Hands off to `skulk doctor --fix`, which owns the environment intelligence
   above. A doctor exit of 0 or 2 (degraded) counts as installed; a fail
   makes the installer exit 1.

Re-running is safe; every step is idempotent.

**The supervised startup wrapper** (`deployment/install/skulk-startup.sh`) is
what launchd and systemd run, through `install-launchd.sh` and
`install-systemd.sh`. Unless `SKULK_AUTO_UPDATE` is turned off, before each
start it:

- runs `git pull`, and re-executes itself once if the pull changed the script,
  so new preparation steps take effect on the same restart;
- runs `uv sync`, with `--inexact` when the node declares a GPU
  `SKULK_LLAMA_CPP_BACKENDS`, has a Foxlight engine wheel installed, or sets
  `SKULK_PRESERVE_VENV_EXTRAS=1`. An exact sync would prune packages outside
  the locked resolution: a source-built GPU llama.cpp binding, the engine
  wheels, or separately installed `skulk.extensions` plugins;
- rebuilds the Rust bindings when the last commit touching `rust/` or the
  root Cargo files has moved;
- on a node other than macOS whose sync was inexact, checks that the
  llama.cpp Python binding still offloads to the GPU, and if not rebuilds it
  from source once at the locked version (CUDA when the declaration says
  `cuda`, otherwise Vulkan). macOS is skipped because that rebuild cannot
  succeed there, and MLX and the Metal `llama-server` cover a Mac;
- rebuilds the dashboard with the same bundled Node.js runtime, so a Linux
  node needs no host npm to keep its UI current. A missing `dist/` stops the
  service unless `SKULK_HEADLESS=1`.

The binding rebuild is watched so it cannot hold a node's startup for long: an
early attempt still downloading slowly after 2 minutes is started over (a
fresh connection is usually fast), an attempt that writes no file and uses no
CPU for 5 minutes is stopped, and all attempts together get 45 minutes
(`SKULK_LLAMA_WHEEL_REBUILD_MAX_SECONDS`). A stopped rebuild leaves the node
without the in-process GGUF engine until its next start, when it is tried
again. The wrapper finally `exec`s `uv run skulk`, so the service manager
tracks Skulk itself.

## Where the code is

| Module | What it does |
|---|---|
| `shared/types/node_facts.py` | `NodeFacts`, `GpuDeviceFact`, `EngineBinaryFact`, the probe result types, `CapabilityConflict`, `CONFLICT_ERROR_CODES`. Pure data. |
| `facts/probe.py` | `gather_node_facts`: GPU detection per platform, imports, binary states, `--list-devices` and other engine probes. |
| `facts/derive.py` | `derive_node_backends`: per-engine precedence, on-demand tags, every conflict. |
| `facts/__init__.py` | The cached process snapshot (`current_node_facts`, `refresh_node_facts`, `known_node_facts`), install eligibility, the startup log line. |
| `facts/inventory.py` | `engine_build_inventory`, `hardware_class_inventory`, native image family inventory. |
| `facts/testing.py` | Helpers for building synthetic facts in tests. |
| `shared/types/profiling.py` | `NodeResources.gather`: advertises tags, builds, classes and conflicts. |
| `shared/backends.py` | Backend vocabulary, declaration variable names, `probe_node_backends`. |
| `api/node_health.py` | Maps conflicts onto `nodeHealth` reasons. |
| `utils/info_gatherer/nvidia_gpu.py`, `windows_gpu.py`, `_dxgi_windows.py`, `system_info.py` | NVML loading, Windows adapter and telemetry sources, Apple chip observation. |
| `doctor/checks.py` | The check registry, `run_checks`, `run_fixes`. |
| `doctor/cli.py` | `skulk doctor` and its flags and exit codes. |
| `provisioning/llama_server.py`, `provisioning/manifest.py` | `ensure_llama_server`, pins and checksums (detail on [Built-in engines](./engines.md)). |
| `main.py` | Startup wiring of managed engines; `doctor` dispatch. |
| `install.sh` (repository root) | The source installer. |
| `deployment/install/skulk-startup.sh`, `install-launchd.sh`, `install-systemd.sh`, `skulk.env.example` | The supervised service wrapper and its installers. |
| `scripts/generate_doctor_docs.py` | Generates `website/docs/node-doctor.md`. |
| `scripts/run_bundled_npm.py` | Runs the Node.js pinned in the uv environment. |
| `_pyinstaller/` | Hooks for frozen builds. |

## What it stores

| What | Where | Owner |
|---|---|---|
| The facts snapshot and its derivation | Memory, one per process (node and each runner) | `skulk.facts` |
| Backends, builds, classes, conflicts | `NodeResources` on `TELEMETRY`, held in every node's `TelemetryView` | The node that observed them |
| Health reasons from conflicts | Computed for `GET /state` from the latest `NodeResources` | The API |
| Managed engine builds | `SKULK_ENGINES_DIR` (default under `SKULK_DATA_HOME/engines`) and installed wheels in the uv environment | Provisioning |
| Startup wrapper log | `~/.skulk/logs/skulk.prep.log`; settings in `~/.skulk/skulk.env` | `skulk-startup.sh` |
| Rust bindings marker | `.venv/.skulk-rust-tree-commit` | `skulk-startup.sh` |
| Bootstrap settings from the installer | `skulk.yaml` in the install directory, model store under `~/.skulk/model-store` | `install.sh`, only when absent |

Nothing in this part enters replicated `State` or the event log.

## How it connects

- **Telemetry**: facts reach the cluster only as `NodeResources` readings on
  `TELEMETRY`. See [Networking and routing](./networking.md).
- **Placement** reads the advertised and on-demand backends, engine builds and
  hardware classes. See [Placement and memory](./placement-and-memory.md).
- **Engines**: which engines exist, how each is provisioned, installed on
  demand, identified and stamped. See [Built-in engines](./engines.md) and
  [Add-on engines](./add-on-engines.md).
- **Workers and runners**: the worker's on-demand installs refresh the facts;
  runners read their own snapshot and resolve engines on disk. See
  [Workers and runners](./workers-and-runners.md).
- **Health and diagnostics**: `nodeHealth` in `GET /state`, doctor results in
  `GET /v1/diagnostics/node`. See [Diagnostics](./diagnostics.md).
- **Dashboard**: conflict badges on topology nodes. See
  [Dashboard](./dashboard.md).
- **Model store**: the installer's bootstrap store config. See
  [Model store](./model-store.md).

## Rules it keeps

- **Detection creates capability.** A GPU never goes unused just because
  nobody declared it.
- **Configuration overrides detection.** An operator's declaration is honored
  even when the node cannot confirm it, apart from a GPU `llama_cpp`
  declaration on a build that reports no GPU offload.
- **Disagreement is always loud.** Every conflict carries concrete values and
  a remediation, and is visible cluster-wide, so a node never silently serves
  on CPU at a fraction of its hardware's speed.
- **One snapshot per process.** Every consumer reads the same facts, so
  advertisement, health and the doctor cannot disagree; nobody probes ad hoc.
- **Derivation is pure.** It takes facts and returns tags and conflicts, so
  the whole pipeline is testable without hardware.
- **Probes never invent or crash.** A failing source means "not observed".
- **An invalid override is never masked** by a managed binary.
- **A node never promises an install it cannot do.** On-demand tags are
  offered only when every install gate holds.
- **The doctor's docs are generated from its checks**, so they cannot drift.
- **Provisioning failure never blocks startup.**
- **Doctor checks stay hash-free**, because they also run inside node
  diagnostics.

## Limits

- **Facts change only on restart or a deliberate refresh.** Installing a
  dependency or editing an environment variable by hand needs a restart.
- **Multi-GPU serving is not implemented.** Detection reports every device,
  but several engines bind to one device; several NVIDIA devices are a
  separate hardware class (`nvidia:multiple-devices`) that some engines
  refuse.
- **Presence-only NVIDIA detection** knows nothing beyond "a device exists",
  so VRAM-based sizing degrades until NVML works.
- **Vendor inference is a guess.** On AMD, the `llama_cpp` binding advertises
  both `vulkan` and `rocm` when undeclared, because the build cannot be told
  apart; declarations are the precise tool.
- **The packaged apps are built elsewhere**; this repository provides the
  freezing hooks, and the app does not update itself.
- **The startup wrapper's GPU binding check** runs only when the sync was
  inexact, and rebuilds with Vulkan unless the declaration says `cuda`.
- **Knobs**: `SKULK_*_BACKENDS` declarations and `SKULK_*_BIN` overrides,
  `SKULK_NODE_PARTICIPATION`, `SKULK_NO_ENGINE_AUTOPROVISION`,
  `SKULK_ENGINES_DIR`; installer flags `--ref`, `--dir`, `--headless`,
  `--with-vllm`; wrapper settings `SKULK_AUTO_UPDATE`, `SKULK_HEADLESS`,
  `SKULK_PRESERVE_VENV_EXTRAS`, `SKULK_LLAMA_WHEEL_REBUILD_MAX_SECONDS`,
  `SKULK_VERBOSITY`. The full list is in the
  [reference](../architecture-reference.md#configuration-knobs).
