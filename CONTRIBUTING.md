<!-- Copyright 2025 Foxlight Foundation -->

# Contributing to Skulk

Thank you for your interest in contributing to Skulk! Skulk is maintained by [Foxlight Foundation](https://github.com/foxlight-foundation) and forked from [exo](https://github.com/exo-explore/exo).

## User-facing completion

Define the user, starting state, public entry point, and successful outcome
before implementation. Use the [user-outcome evidence checklist](website/docs/human-release-qualification.md#user-outcome-evidence-checklist)
to distinguish an accepted component from a product a new user can use.
Missing enrollment or an unavailable prerequisite blocks the corresponding
readiness claim, even when CI and an internally configured deployment pass.
Record cross-repository owners, dependencies, artifact versions, merge and
deployment status, and acceptance evidence in private `foxlight-docs`; keep
public summaries sanitized. This does not authorize production changes or
replace existing release qualification.

## Getting Started

Native preservation export belongs in `store/preservation_export.py`; closure
mapping in `preservation_closure.py` derives from normal card/download semantics.
Offline recovery belongs in `store/preservation.py`; its local CLI
is `store/preservation_cli.py`. Use synthetic bundles, generated test keys and
new temporary homes. Never point recovery tests at live stores or personal Skulk
homes. Validate recipient trust, tamper rejection, separate code permission,
interrupted publication and a fresh process reading the normal offline catalog.
The standalone public dependency remains independent of Skulk and is pinned to
an immutable public source revision.
The `_pyinstaller/` build hook retains its JSON schemas and version metadata;
verify a frozen consumer outside the checkout when changing that dependency.

Managed plugin adapter work belongs in `src/skulk/extensions/managed.py`; keep
provider implementations and their dependency environments outside Skulk.
Use isolated test state for owner connection records, never production setup.
The optional cached discovery contract and local registration format are documented
in [Extensions](website/docs/extensions.md#separately-supervised-plugin-owners).
Generic offline installer changes belong in `extensions/runtime_artifacts.py`,
`runtime_files.py`, `runtime_integrity.py`, `runtime_install.py` and
`runtime_selection.py`. Exercise them with synthetic signed
artifacts and empty protected test roots; never install test dependencies into
the Skulk environment or reuse production operation journals.
The `skulk-plugin-service setup` command creates a separate nonroot system service;
do not run it against production during development checks. Unit templates and
setup recovery tests belong alongside `service_setup.py` and the standalone
`service_registration.py` helper, with OS effects injected into isolated fixtures.
Validate real LaunchDaemon/systemd behavior and reboot recovery on the explicitly
assigned qualification host before claiming unattended installation support.
Guided terminal installation lives in `extensions/terminal_install.py`. Its terminal
effects are injectable; test the complete workflow against real manager IPC and
synthetic signed artifacts, including disconnects, hidden credentials and distinct
owner decisions. Keep plugin-specific setup and approval policy out of this module.

Declarative model resources live in `src/skulk/resources/` so the normal uv build
includes them in both wheels and source distributions. The root `resources`
symlink preserves existing source tooling and desktop bundle paths; edit the
package files rather than creating a second copy. Verify packaging changes with
`uv build` and an installation outside the checkout, without resource environment
overrides. A successful editable install does not establish wheel completeness.

To run Skulk from source:

**Prerequisites:**
- [uv](https://github.com/astral-sh/uv) (for Python dependency management)
  ```bash
  brew install uv
  ```
- [mactop](https://github.com/metaspartan/mactop) (for hardware monitoring on Apple Silicon)
  ```bash
  brew install mactop
  ```
- [node](https://github.com/nodejs/node) (for building the dashboard)
  ```bash
  brew install node
  ```
- [Nix](https://nixos.org/download/) (for `nix fmt`, `nix flake check`, and the repo dev shell)
- [rust](https://github.com/rust-lang/rustup) (to build Rust bindings, nightly for now)
  ```bash
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
  rustup toolchain install nightly
  ```

```bash
git clone https://github.com/foxlight-foundation/Skulk.git
cd Skulk/dashboard-react && npm install && npm run build && cd ..
uv sync
uv run skulk
```

Skulk's runtime contract on macOS follows the `uv` environment and the
official `mlx`/`mlx-metal` wheel stack. Nix is used for reproducible
development tooling and validation, not as a hidden alternate MLX runtime.

Native capability contracts use the public kernel cohort pinned in
`pyproject.toml`/`uv.lock`; `uv sync --frozen` acquires those exact release wheels.
The resolver targets Apple Silicon and Linux x86_64/aarch64, matching the actual
MLX binary architectures. Installation still checks each wheel's interpreter
and platform tags. To qualify a disposable independently signed native fixture,
run `scripts/qualify_native_staging.py --help` with the project interpreter;
it stages a disabled generation in a new directory and never starts an owner.
For normal installed startup, `scripts/qualify_native_startup.py --help` accepts
an independently signed cleanup-capable native fixture and explicit disposable
publisher trust. It exercises the real manager, offline installer and service,
including abrupt owner death/restart, shutdown, retained synthetic state and
revocation. Run it with the full frozen project environment on each platform;
prepared Core test sources do not qualify this path. The receipt covers the
measured platform and exact build, not full node bootstrap, live invocation,
real application-state migration or a packaged application.

`scripts/qualify_native_inference.py --help` exercises two independently signed
runtime5 applications through the real Core TCP routers and normal manager,
installer, owner and author processes. It covers original enrolled-client
identity, exact effect/domain permissions, delegation, active revocation,
uncapped generation with independent health, and complete resource cleanup.
Use fresh disposable fixture/manager paths and the full frozen environment.
This gate does not qualify provider accounts, streaming, distributed execution
or a real application's protected-state migration.

## Project Structure

Skulk is built with a mix of Rust, Python, TypeScript (React for the dashboard), and the codebase is actively evolving.

### Key directories:
- `src/skulk/` — Python backend (inference, API, store, worker, routing)
- `dashboard-react/` — React dashboard (Skulk UI)
- `rust/` — Rust components (networking, libp2p, PyO3 bindings)
- `rust/vendor/libp2p-gossipsub/` — Pinned subscription-reannouncement backport; its `FOXLight-PATCH.md` records source provenance, local changes and the focused regression command
- `rust/vendor/zenoh-link-tls/` — Pinned Zenoh TLS link with upstream's flush fix; its `FOXLight-PATCH.md` records the same, and when to remove it

Native source archives must carry both pinned networking backports, not resolve
unmodified registry packages or reach back into a checkout. CI runs each
backport's library suite, then builds with the reader's Maturin version and checks
the actual extracted archive against the source, production dependency lock and
root typing stub required to retain PEP 561 metadata when rebuilding a wheel:

```sh
uvx --python 3.13.13 --from maturin==1.15.0 maturin sdist \
  --manifest-path rust/skulk_pyo3_bindings/Cargo.toml --out target/bindings-sdist
uv run python scripts/check_bindings_sdist.py --directory target/bindings-sdist
```

Use an empty output directory so an older archive cannot satisfy the check. This
verifies packaging and dependency resolution; native wheel builds and live
cluster qualification remain separate checks.

- `Foxlight-Foundation/foxlight-model-registry/seed/cards/`: curated model cards, in the model registry repository; Skulk ships no model cards
- `resources/model_registry/`: the embedded TUF roots for the signed model-card registry (`root.json` is the newest, `1.root.json` anchors preservation proofs)
- `src/skulk/worker/runner/test_video/foxlight--test-video.toml`: the synthetic test video engine's card, beside the engine; it names no artifact, so the registry can never supply it
- `resources/speech_reference_voices/` — Checksummed bundled TTS conditioning audio and exact transcripts
- `deployment/logging/` — VictoriaLogs + Grafana stack and Vector config
- `docs/` — Technical documentation
- `docs/model-runtime-notes/` — Internal per-model clustered runtime notes

### Dashboard (React)

The Skulk dashboard is a React + TypeScript + styled-components app in `dashboard-react/`. Key areas:

- `src/components/pages/` — Top-level views (ChatView, DownloadsPage/ModelStore)
- `src/components/cluster/` — ClusterCard, PlacementManager, RunningInstanceCard
- `src/components/layout/` — HeaderNav, SettingsPanel, InstancePanel, ConversationPanel, StoreRegistryTable
- `src/components/chat/` — ChatForm, ChatMessages, ChatModelSelector
- `src/components/topology/` — TopologyGraph, ClusterNode, capability satellites and flyout (`CapabilitySatellite`, `CapabilityFlyout`, `capabilityActions.ts`)
- `src/components/capabilities/` — CapabilityPanel, the drawer for one capability node (overview, surfaces, actions)
- `src/stores/` — Zustand stores (chatStore, uiStore) with localStorage/sessionStorage persistence
- `src/hooks/` — useClusterState, useConfig, useModelPicker
- `src/auth/` — Browser operator pairing and in-memory credential transport; its public protocol fixtures are checked against Python pairing proofs. Credentials must bypass Redux and browser persistence.
- `e2e/` — Explicit Playwright qualification against a running Skulk dashboard

To run the dashboard in dev mode:
```bash
cd dashboard-react && npm run dev
```
This starts a Vite dev server on port 3000 with hot reload. The dev server proxies API calls to `http://localhost:52415` (the Skulk backend).

### Backend

- `src/skulk/api/main.py` — FastAPI server (OpenAI, Claude, Ollama API compatibility)
- `src/skulk/master/` — Master node (placement, election, event sourcing)
- `src/skulk/recovery/` — Restart recovery: each node's on-disk record of what a cold-started cluster should bring back
- `src/skulk/worker/` — Worker node (inference, runner management, download coordination)
- `src/skulk/shared/models/video_memory.py` and `src/skulk/worker/runner/mlx_video/memory.py`: shared staged native weight accounting and per-request header/workspace/decode admission. Changes must preserve master/worker agreement, unknown-layout fallback, bounded metadata reads, live-pressure cleanup and immutable engine JSON compatibility.
- `src/skulk/shared/models/separation.py`: immutable source-separation model metadata. Keep task/section, exact tensor selection, stem ordering and actual transformer geometry aligned with the registry schema. Serving limits and readiness belong to runtime admission.
- `src/skulk/worker/runner/`: one package per engine runner (MLX text, image, embeddings, speech, llama.cpp, llama-server, vLLM, RPC donor); `comfy/` drives a headless ComfyUI server for the audio-video engine, `mlx_video/` supervises isolated Apple GPU video jobs, `test_video/` renders synthetic clips without a GPU, and `video_plan.py` resolves shared geometry and duration. `video_input.py` supplies standalone bounded source preparation to isolated engine interpreters; `video_input_process.py` supervises its deadline and cleanup
- `packaging/skulk-mlx-video/`: native video wrapper and hash-locked binary dependencies for the owned offline wheel; weights stay in separately selected model bundles. Its candidate/promotion workflow never resolves dependencies during placement. Both standalone bundled helpers (`video_input.py` and `video_observability.py`) trigger candidate assembly and isolated validation. Pinned decode/keyframe interfaces under `.mlx_typings/ltx_core_mlx/model/video_vae/` and `.mlx_typings/ltx_pipelines_mlx/` must match the actual upstream signatures.
- `packaging/skulk-demucs/`: initiative-only isolated HTDemucs adapter and native media/probe verification, supervised by `src/skulk/worker/runner/demucs/process.py`. The `contracts.py` repository symlink points at the canonical dependency-light `shared/types/audio_separation.py`; the producer copies its ordinary bytes into the standalone wheel. Target locks and `python.json` pin the complete offline dependency/interpreter inputs. `build_wheel.py` requires clean source commits and all outputs outside the checkout; `verify_package.py` installs a fresh private candidate and verifies expanded bytes against the original wheels. Shared package schemas, fresh bootstrap and cached source/Python/venv/import verification live in dependency-light `src/skulk/provisioning/demucs_package.py`; `package_inputs.py` links the same source. Core must not import standalone build tools. The bootstrap command runner owns supervision; verification cancellation checkpoints propagate to its owner. Do not install these candidate dependencies in Core or Studio. Run producer tests with `PYTHONPATH=packaging/skulk-demucs python -m unittest discover -s packaging/skulk-demucs/producer_tests` and strict build typing with `basedpyright --project packaging/skulk-demucs/pyrightconfig.build.json --pythonpath <Core-3.13-python>`. Contract/process tests use normal Core pytest; `verify_runtime.py` and strict native typing run under the separate native interpreter. There is no ready backend, public route or production cache installer until the remaining integration is complete.
- `src/skulk/engines/`, `src/skulk/provisioning/engine_*.py` and `src/skulk/worker/runner/engine_package/`: engine packages (add-on engines), engines that reach a node as signed packages instead of being built into Skulk. Core holds no engine name; an engine's own adapter and release files live in the separate engine packages repository. Tests build, sign and install a small real package with `src/skulk/engines/tests/package_fixtures.py` (`install_test_package`), so a test changes real generation directories under a temporary root. Run `uv run pytest src/skulk/engines/tests src/skulk/provisioning/tests/test_engine_packages.py src/skulk/provisioning/tests/test_engine_install.py src/skulk/provisioning/tests/test_engine_index.py src/skulk/provisioning/tests/test_engine_trust.py src/skulk/doctor/tests/test_engine_package_checks.py`. Keep three properties under test when changing this code: a node with no package is unchanged down to its telemetry bytes, an optional new manifest claim does not change the identity of an earlier manifest, and the off switch (`engines.packages_enabled`, `SKULK_ENGINE_PACKAGES_DISABLE`) makes every reader see none.
- `src/skulk/provisioning/native_install_process.py` and `_native_install_guard.py`: owned native bootstrap command execution, bounded private output, cancellation and parent-loss supervision. Run `uv run pytest src/skulk/provisioning/tests/test_native_install_process.py` for actual process-group and inherited-lock regressions; native CI repeats them on all three architectures. `scripts/stage_demucs_candidate.py` then installs the exact candidate through this supervisor with its verified bundled Python as guardian. Frozen Core must supply that independent Python and retain the guardian's source through the freezer hook/spec. Never reap the group leader or remove installation files before descendant drain; retain the original handle and retry `drain()` after cleanup failure.
- `src/skulk/provisioning/demucs_runtime.py`: owned CPU/MPS library cache preparation, offline recovery and atomic selection; no worker/ready-backend registration yet. Run its data-only refusal/reuse tests in `provisioning/tests/test_demucs_runtime.py`, then actual sealed-package preparation separately. `utils/runtime_files.py` is the common filesystem/fence implementation; `extensions/runtime_files.py` retains compatibility exports. Keep device/build probes and generation cleanup bound to the original owner, never a mutable receipt or a reused PID.
- `packaging/skulk-audio-cpp-speech/`: separately installed audio.cpp speech server wheels (CPU, Vulkan, CUDA) from their own pinned upstream revision, independent of the music packages; `pin.json` is the single build input, `assemble.py` fills the per-variant template, and `.github/workflows/audio-cpp-speech-engine-wheel.yml` builds candidates on pull requests and promotes exact earlier bytes on manual dispatch. Run `uv run pytest src/skulk/shared/tests/test_audio_cpp_speech_package.py` after changing the pin, the template or the promotion verifier
- `packaging/skulk-audio-cpp-cpu/`: separately installed audio.cpp music server wheel; `.github/workflows/audio-cpp-engine-wheel.yml` builds CPU-capable packages for the four supported OS/CPU architectures (macOS ARM64, Linux amd64/arm64, Windows amd64) from the pinned upstream source
- `packaging/skulk-ace-step/`: independent native ACE package/process source. `fetch_archives.py` uses committed object URLs/sizes/digests without index resolution; `build_ace_step.py` requires clean committed source, selected architecture locks and the complete wheelhouse/interpreter. Source curation and its explicit inference namespace override are versioned inputs; model-repository Python is excluded. Canonical private music/WAV contracts are links in the repository and regular bytes in sealed wheels. Build-time tests run with `uv run pytest packaging/skulk-ace-step/producer_tests`; build typing uses `pyrightconfig.build.json` with Core Python 3.13. Native checks are named `runtime_checks/check_*.py` and run only in the separate installed Python 3.12 through `verify_runtime.py`; its native typing project is `pyrightconfig.json`. `scripts/stage_ace_step_candidate.py` uses Core's actual owned bootstrap supervisor; stager and verifier select the same explicit package variant. The native boundary workflow builds twice and executes fresh offline packages for three CPU targets, Linux x86_64/ARM64 CUDA and Linux x86_64 ROCm. ROCm's pure metapackage is reproduced twice offline with separately pinned source/build tools. Hosted GPU-package checks exercise CPU boundaries, not real GPU execution. No model load/generation qualification or ready Core backend is implied; keep outputs outside clean source and complete full Core gates before committing changes.
- `src/skulk/worker/runner/ace_step/`: Core-only native music selected-artifact observation, admitted model/task adapter, process supervision, pre-write workspace/result custody and independent WAV verification. Inference libraries remain in the separate native package. Run its ownership/control/model regressions with ordinary Core pytest; these synthetic process/file tests do not qualify model execution. Shared card/layout/policy tests live in `shared/models/tests/`; `native-music-headers/` retains only exact bounded original prefixes and grouped metadata, never weight bodies. Keep `tests/__init__.py` so its process/resident/model test basenames remain distinct from other engines under the default global pytest collector. Model-policy fields alone do not activate a backend; Worker and shared peak-memory admission integration remain required.
- `scripts/verify_audio_cpp_promotion.py`: verifies previously tested audio.cpp wheels before workflow publication; CPU/Metal promotion takes a JSON filename-to-SHA-256 map covering all four platforms, the three POSIX platforms, or Windows `win_amd64` alone at one version, while GPU promotion takes a one-entry map selecting the qualified platform filename. A plain digest is accepted only for a source run containing one GPU wheel. Supply it as `publish_sha256` together with `publish_run_id`; every selected wheel must also pass attestation verification, and only verified paths are published. Package publication does not establish a model support claim.
- `packaging/skulk-audio-cpp-vulkan/`: separate Linux amd64 and Windows amd64 Vulkan music server wheels, built by the same pinned workflow; their caches and executable digests remain distinct from the CPU package
- `packaging/skulk-audio-cpp-cuda/`: separate native Linux amd64 (SM 8.9), arm64 (GB10 SM 12.1), and Windows amd64 (SM 7.5/8.0/8.6/8.9) CUDA music server wheels; each platform artifact and exact hardware/model claim requires its own qualification
- `src/skulk/shared/tests/fixtures/model_cards/`: fixture copies of a few registry cards (and their architecture sidecars), for tests only; tests load them through `src/skulk/shared/tests/model_card_fixtures.py`
- `src/skulk/worker/tests/fixtures/`: exact published artifact fixtures for runner integration regressions, including external companion repository layouts; these are test data and never a runtime catalog
- `src/skulk/store/` — Model store (registry, downloads, config, model optimizer)
- `src/skulk/operator/` — Stable operator identity, quorum certification,
  crash-fault consensus, bounded dormant proposal lifecycle, and
  encrypted/public authority persistence. It also owns the designated-gateway
  local key provider, paired-WebSocket relay configuration/connector,
  self-service relay registration (`relay_registration.py`), the
  `skulk operator pair`, `configure-relay`, `forget-relay`, and `devices`
  commands, and single-use device pairing plus credential lifecycle; the
  matching FastAPI routes, relay-only canonical API guard, and runtime relay
  ingress supervisor live in `src/skulk/api/operator_auth.py`,
  `src/skulk/api/operator_gateway.py`, and
  `src/skulk/api/operator_remote_access.py`. It is a
  separate security plane from event-sourced inference state; do not place its
  secrets or mutable authorization records in `State`, telemetry, diagnostics,
  or ordinary events.
- `src/skulk/shared/` — Shared types, constants, topology
- `website/docs/` — Docusaurus documentation source, including API guide and model-capability docs
- `scripts/publish_docs_export.py` — Exact source and OpenAPI identities from a
  successfully built documentation channel for independently branded mirrors

Documentation publishing remains owned by the product repository. A successful
stable/next push build exports `docs-export.json` and `openapi.json` alongside
each channel's site. The manifest binds that matrix checkout, not the workflow
trigger revision; its SHA-256 values cover the generated API, original sidebar,
and tracked guides/images. Consumers must verify those identities before
publication. Do not replace guides, flatten navigation or maintain a second
copy of normative product documentation in a presentation repository. A failed
build or obsolete workflow run does not replace the last working publication.

The preferred user documentation is `https://docs.foxlight.ai/skulk/`, with
development documentation at `/skulk/next/`. GitHub Pages remains a usable
publication source: its guide canonicals and Open Graph URLs point to the
matching branded channel, including after client navigation. The workflow
applies the same metadata wrapper to older stable checkouts without modifying
their guides or API contracts. Duplicate-host sitemaps are omitted from Pages;
the branded publisher owns sitemap discovery. TypeDoc is not mirrored there and
keeps its existing GitHub Pages destination.

## Development Guidelines

Before starting work:

- Pull the latest source to ensure you're working with the most recent code
- Keep your changes focused — implement one feature or fix per pull request
- Avoid combining unrelated changes, even if they seem small

This makes reviews faster and helps us maintain code quality as the project evolves.

When a branch is release-worthy or bumps the project version, update both
`CHANGELOG.md` and the public docs release notes under `website/docs/` in the
same change.

## Pull Request Review Loop

When working an active PR, use this review loop:

1. Inspect the PR for new review comments, unresolved threads, and failing checks.
2. Rank each comment on the repository's 1–5 severity scale.
3. Ignore severity 1–2 comments.
4. Defer severity 3 comments unless maintainers explicitly ask for them in the current PR.
5. Fix severity 4–5 comments with the smallest correct change.
6. Add or update focused tests for every correctness fix.
7. Run focused validation before replying.
8. Reply on each addressed thread with the concrete fix.
9. Resolve only threads that are actually addressed.
10. Repeat until there are no unresolved severity 4–5 comments, or stop and escalate if the change becomes ambiguous, broad, or blocked.

## Code Style

Write pure functions where possible. Leverage the type systems available to you — Rust's type system, Python type hints, and TypeScript types. Comments should explain why you're doing something, not what the code does — especially for non-obvious decisions.

Run `nix fmt` to auto-format your code before submitting.

For the React dashboard:
- Use styled-components for styling (no CSS modules or Tailwind)
- Use Zustand for state management (not Redux or Context)
- Use individual selectors from stores to avoid unnecessary re-renders
- Follow the existing component patterns (styled components at top, component function at bottom)

## Model Cards

Skulk uses TOML-based model cards to define model metadata and capabilities.
Skulk ships no model cards: when a model is downloaded, so is its card. The
signed external registry is the curated source of truth, and local custom cards
remain explicit operator overrides. Model-card locations are:
- `Foxlight-Foundation/foxlight-model-registry/seed/cards/` for curated cards and the registry candidate workflow
- `src/skulk/worker/runner/test_video/` for the synthetic test video engine's card
- `src/skulk/shared/tests/fixtures/model_cards/` for fixture copies of registry cards, used by tests only
- `~/.skulk/custom_model_cards/` for user-added custom models

### Adding a Model Card

Do not add a model card to Skulk. Submit it to
the private registry as one exact artifact (one card per quant/file), pin a full
40-character source revision and exact GGUF file where applicable, then attach
runtime qualification evidence. Structural validation alone must leave it a
candidate. Card edits also go to the registry, never into Skulk:
`test_skulk_ships_no_model_cards` fails on any TOML declaring a `model_id` under
`src/skulk/resources`. A test that needs a real card uses a fixture copy under
`src/skulk/shared/tests/fixtures/model_cards/`.

To add a new model, create a TOML file with the following structure:

```toml
model_id = "mlx-community/Llama-3.2-1B-Instruct-4bit"
n_layers = 16
hidden_size = 2048
supports_tensor = true
tasks = ["TextGeneration"]
family = "llama"
quantization = "4bit"
base_model = "Llama 3.2 1B"
capabilities = ["text"]
context_length = 131072

[storage_size]
in_bytes = 729808896
```

### Required Fields

- `model_id`: Hugging Face model identifier
- `n_layers`: Number of transformer layers
- `hidden_size`: Hidden dimension size
- `supports_tensor`: Whether the model supports tensor parallelism
- `tasks`: List of supported tasks (`TextGeneration`, `TextToImage`, `ImageToImage`)
- `family`: Model family (e.g., "llama", "deepseek", "qwen")
- `quantization`: Quantization level (e.g., "4bit", "8bit", "bf16")
- `base_model`: Human-readable base model name
- `capabilities`: List of capabilities (e.g., `["text"]`, `["text", "thinking"]`)

### Optional Fields

- `context_length`: Maximum context window size in tokens (derived from `max_position_embeddings` in config.json)
- `components`: For multi-component models (like image models with separate text encoders and transformers)
- `uses_cfg`: Whether the model uses classifier-free guidance (for image models)
- `trust_remote_code`: Whether to allow remote code execution (defaults to `false` for security)

### Capabilities

The `capabilities` field defines what the model can do:
- `text`: Standard text generation
- `thinking`: Model supports chain-of-thought reasoning
- `image_edit`: Model supports image-to-image editing (FLUX.1-Kontext)

These coarse capability tags are intentionally broad. They help with catalog
badges and filtering, but they are not the full runtime behavior contract.

### Extended Capability Sections

Model cards can now optionally declare refined model behavior through structured
sections:

- `[reasoning]`
  - `supports_toggle`
  - `supports_budget`
  - `format`
  - `default_effort`
  - `disabled_effort`
- `[modalities]`
  - `supports_audio_input`
  - `supports_native_multimodal`
- `[tooling]`
  - `supports_tool_calling`
  - `tool_call_format`
- `[runtime]`
  - `prompt_renderer`
  - `output_parser`

These sections are optional. Existing cards still work without them.

At runtime, Skulk resolves the model card plus conservative model-family
defaults into a normalized capability profile. That resolved profile drives
model-aware reasoning defaults, prompt rendering, output parsing, and the
additive `resolved_capabilities` metadata returned by `/v1/models`.

For the full field reference and examples, see:
- [website/docs/model-cards.md](website/docs/model-cards.md)
- [website/docs/model-capabilities.md](website/docs/model-capabilities.md)

### Security Note

By default, `trust_remote_code` is set to `false` for security. Only enable it if the model explicitly requires remote code execution from the Hugging Face hub.

## Configuration

Skulk uses `skulk.yaml` for cluster configuration. Key sections:

- `model_store` — Store host, paths, staging, download settings
- `inference` — KV cache backend selection (`default`, `optiq`, `turboquant_adaptive`, etc.)
- `logging` — Centralized log aggregation (enabled toggle, ingest URL)
- `hf_token` — HuggingFace API token

Configuration can be edited directly in `skulk.yaml` or through the dashboard Settings panel. Changes made via the dashboard are synced to all nodes automatically via gossipsub.

## Centralized Logging

Skulk supports shipping structured logs from all cluster nodes to a central [VictoriaLogs](https://docs.victoriametrics.com/victorialogs/) instance via [Vector](https://vector.dev/).

### Setup

1. **Deploy the logging stack** on a central server (e.g. via Portainer):
   ```bash
   docker compose -f deployment/logging/docker-compose.yml up -d
   ```
   This starts VictoriaLogs (port 9428) and Grafana (port 3000).

2. **Configure logging** in the dashboard Settings panel, or in `skulk.yaml`:
   ```yaml
   logging:
     enabled: true
     ingest_url: http://<logging-server>:9428/insert/jsonline?_stream_fields=node_id,component&_msg_field=msg&_time_field=ts
   ```
   Settings are synced to all nodes via gossipsub.

3. **Install Vector** on each node:
   ```bash
   brew install vectordotdev/brew/vector
   ```
   (Vector is also available via `nix develop` if using the nix dev shell.)

4. **Run Skulk piped through Vector**:
   ```bash
   uv run skulk 2>/dev/tty | vector --config deployment/logging/vector.yaml
   ```
   stderr goes to the terminal (human-readable), stdout goes to Vector → VictoriaLogs.

5. **Update the VictoriaLogs URL** in `deployment/logging/vector.yaml` if your logging server is not at `192.168.0.118:9428`.

### Browsing Logs

- **VictoriaLogs VMUI**: `http://<logging-server>:9428/select/vmui/`
- **Grafana**: `http://<logging-server>:3000` (login with the credentials configured in your skulk.yaml logging section or set during stack deployment)

## API Adapters

Skulk supports multiple API formats through an adapter pattern. Adapters convert API-specific request formats to the internal `TextGenerationTaskParams` format and convert internal token chunks back to API-specific responses.

### Existing Adapters

- `chat_completions.py`: OpenAI Chat Completions API
- `claude.py`: Anthropic Claude Messages API
- `responses.py`: OpenAI Responses API
- `ollama.py`: Ollama API (for OpenWebUI compatibility)

For detailed API documentation, see [docs/api.md](docs/api.md).

## Testing

Native ACE preparation checks live in
`packaging/skulk-ace-step/runtime_checks/check_probe.py` and run in the separately
installed Python 3.12 suite through `verify_runtime.py`. They exercise real CPU
library math and the private supervised CLI without model weights. CUDA policy
cases use controlled CPU math; physical accelerator/model qualification remains
separate. The native strict typing project includes these checks. Probe receipts
establish package/device availability, while loaded-model receipts bind the exact
model and observed component policy.

Skulk relies heavily on manual testing at this point in the project, but this is evolving. Before submitting a change, test both before and after to demonstrate how your change improves behavior. Do the best you can with the hardware you have available — if you need help testing, ask and we'll do our best to assist. Add automated tests where possible.

The React dashboard has Storybook stories for key components:
```bash
cd dashboard-react && npx storybook dev -p 6007
```

Dashboard component tests and the production build run locally with:

```bash
cd dashboard-react
npm run test
npm run test:webkit
npm run build
```

`npm run test` runs every component test in Chromium. `npm run test:webkit`
runs a smaller set in WebKit at a phone's size with touch input, because Safari
and every iPhone browser use WebKit, which handles focus and input differently
(it does not focus a pressed button). Install that browser once with
`npx playwright install webkit`. Add a suite to the `webkit-phone` project in
`vite.config.ts` when it covers menus, focus, pointer input or layout that a
phone could see differently.

The joined operator-access qualification is opt-in because it executes a real
`paired-websocket-service` binary from the sibling `skulk-relay` repository.
It starts an isolated loopback relay and a minimal relay-only Skulk API with
temporary authority state; it does not discover, join, or mutate a fleet:

```bash
SKULK_PAIRED_RELAY_BINARY=/absolute/path/to/paired-websocket-service \
uv run pytest src/skulk/operator/tests/test_joined_relay_integration.py
```

The test runs both version-one warm lanes and version-two on-demand lanes with
a binary built from reviewed relay source supporting `provision-on-demand`.
It proves QR package generation, Ed25519 device proof, credential
exchange, authenticated canonical `/state`, token rotation, paired-device
listing, revocation, and rejection of revoked credentials through the actual
opaque carrier and pinned inner TLS connection. It also opens new connections
after a signed lease renewal and recreates both the gateway and relay while
retaining the same app pairing material. Test listeners use generated loopback
ports and protected temporary files. This does not prove relay-side durable
fencing, physical-device compatibility, or hosted capacity.

The separate `bench/operator_workload_fixture.py` serves deterministic canonical
reads and synthetic chat/PCM streams behind the real on-demand gateway and
pairing service without constructing a Node. Its local lifetime, protected QR,
watchdog, tests and source-pinned schema validator are documented in
[Isolated operator workload fixture](website/docs/operator-workload-fixture.md).
It is not an observed workload profile or relay capacity result.
The explicit programmatic public-rehearsal hook requires a separately reviewed
bounded, independently expiring ingress controller with verified cleanup; no CLI
enables it. Its run-bound hostname gate does not attest provider ownership.
The public hook starts before the carrier, so its controller awaits public
readiness after fixture startup and before showing pairing. Public route startup
has a 120-second ceiling within the existing whole-session lease; local/private
readiness retries are unchanged.
`bench/observe_operator_workload.py` adds fixed-vocabulary flow controls and a
bounded aggregate recorder pipe. The same contract documents artifact pins,
opt-in recorder tests, measurement boundaries, and physical-device prerequisites.

The live vision test is deliberately explicit because it places a real image
through the built-in dashboard and a running model. Provide the dashboard URL,
the exact mounted model ID, and a local PNG fixture:

```bash
cd dashboard-react
SKULK_DASHBOARD_URL=http://localhost:52415 \
SKULK_VISION_MODEL=mlx-community/Qwen3-VL-4B-Instruct-4bit \
SKULK_VISION_IMAGE_PATH=/absolute/path/to/portrait.png \
npm run test:e2e:vision
```

The test verifies the exact uploaded bytes in the completion request and checks
the rendered answer for the portrait's identity, clothing, and background.

## Licensing and File Headers

Skulk is licensed under the Apache License, Version 2.0 (see `LICENSE`). The
project began as a fork of exo, and the upstream attribution lives in the
`NOTICE` file as Apache 2.0 intends; do not remove or edit the exo entry
there.

Header conventions:

- New files authored for Skulk carry a Foxlight Foundation copyright header
  in the file's comment style, for example
  `<!-- Copyright 2025 Foxlight Foundation -->` or
  `# Copyright 2025 Foxlight Foundation`.
- Substantive modifications to files inherited from exo should add a
  `Modifications Copyright 2025-2026 Foxlight Foundation` line beneath any
  existing upstream header rather than replacing it. Where inherited files
  have no header, the repository-level `NOTICE` and git history carry the
  attribution.
- Contributions are accepted under Apache 2.0 (inbound = outbound). By
  submitting a pull request you license your contribution under the same
  terms.

## Branching Model

Day-to-day work branches from `dev` and merges back to `dev` via pull
request. `main` is the release branch: it only advances when `dev` is
promoted as part of a release cut, so `main` always reflects a tested,
releasable state. Open pull requests against `dev` (the repository
default); release promotion PRs from `dev` to `main` are opened by the
maintainers.

### Hotfixes, back-merges and release notes

A hotfix may be released straight from `main`. The same day, merge `main`
back into `dev` with a merge commit (never a squash or rebase, which would
leave the hotfix commits looking unmerged), keep `dev`'s changes where they
overlap, and make sure `dev` carries a version after `main`'s. Otherwise the
next release from `dev` silently drops the fix, and `dev` builds carry the
released version number.

Three workflows enforce this:

- `backmerge-alarm` opens one "Back-merge main into dev" issue (label
  `backmerge`) whenever `main` has ordinary commits `dev` lacks, or `dev`'s
  version is not after `main`'s, and closes it once `dev` catches up. Merge
  commits are ignored, so a normal promotion does not trigger it. It runs on
  pushes to `main` and `dev` and daily.
- `release-pr-check` fails a pull request into `main` that changes the project
  version unless it includes a dated `## [X.Y.Z] - YYYY-MM-DD` section in
  `CHANGELOG.md`, `website/docs/release-notes/X.Y.Z.md`, that page's entry in
  `website/sidebars.ts`, and `uv.lock` at the same version. A placeholder such
  as `## [X.Y.Z] - Unreleased` keeps it red until the date is set at
  promotion.
- `changelog-check` fails a pull request into `dev` that changes what ships
  (`src/`, `dashboard-react/src/`, `rust/` or `packaging/`, tests aside)
  without adding a line under `## [Unreleased]` in `CHANGELOG.md`. Write the
  line for users: what they will notice, in plain words. A back-merge passes
  because it brings its release's section. A change no user can notice, such
  as a refactor or a CI change, takes the `no-changelog` label instead.

All three run `scripts/check_release_branches.py`, which you can run locally:

```bash
python3 scripts/check_release_branches.py backmerge
python3 scripts/check_release_branches.py release-pr --base origin/main
python3 scripts/check_release_branches.py changelog --base origin/dev
```

### Fresh-install release qualification

An end-to-end run against an existing configured fleet is regression coverage,
not proof that a new installation works. Before a release promotion, the
candidate commit must pass the fresh-install qualification matrix through the
public `skulk-test-harness` command. After `dev` is promoted to `main`, the
shipping qualification repeats the matrix using the literal installer command
from the README. The release or tag is not published until both runs are green.

The candidate profile installs a full commit ID; the shipping profile supplies
no ref or Skulk runtime overrides. Both profiles require the installer-generated
single-node configuration and the shipped transport/backend defaults.

Release operators run:

```bash
# Before dev -> main
uv run skulk-harness fresh-install qualify \
  --profile candidate --expected-commit <full-dev-sha> \
  --config <private-fresh-install-config>

# After promotion, before release/tag publication
uv run skulk-harness fresh-install qualify \
  --profile shipping \
  --expected-commit <full-promoted-main-sha> \
  --config <private-fresh-install-config>
```

The green reports must cover Apple Silicon, AMD Linux, and a clean RunPod
NVIDIA pod. A configured-fleet battery is not an acceptable substitute.

After the automated candidate matrix passes, a human tester exercises the same
exact commit through the first-install dashboard journeys in the
[human release qualification guide](website/docs/human-release-qualification.md).
Human acceptance supplements the automated gate; it cannot replace a failed or
incomplete harness matrix. Any product, shipped-default, installer, dashboard,
or model-card change made in response to human testing creates a new candidate
that must repeat the automated qualification before promotion.

## Submitting Changes

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Commit your changes (`git commit -am 'Add some feature'`)
4. Push to the branch (`git push origin feature/your-feature`)
5. Open a Pull Request and follow the PR template

## Reporting Issues

If you find a bug or have a feature request, please open an issue on GitHub with:
- A clear description of the problem or feature
- Steps to reproduce (for bugs)
- Expected vs actual behavior
- Your environment (macOS version, hardware, etc.)

## Questions?

Open an issue or discussion on the [Skulk repository](https://github.com/foxlight-foundation/Skulk).


Managed plugin service development uses `skulk-plugin-service setup` for the
explicit local system installation and `skulk-plugin-service manage` for subsequent
typed operations through its generated connection. Source configuration, release
inspection and durable download/staging are documented in the
[API guide](website/docs/api-guide.md#private-release-inspection-and-installation).
Use signed fixture feeds for tests; do not put private feed tokens in shell
arguments, committed fixtures or ordinary diagnostic output.


Optional installed-plugin local setup uses the fixed signed `__setup__.py`
entrypoint, or the `setup` launcher a signed wheel declares under
`skulk.capability_runtime`, and `skulk-plugin-service setup-plugin <managed-id> -- <setup-fields>`.
Generic path discovery, runtime verification and inherited installation fencing
live in `extensions/local_setup.py`; provider-specific prompts stay in the plugin.
Tests cover actual offline runtime execution and terminal/fence inheritance without
performing privileged OS registration.

### Dashboard component gallery

Shared presentation primitives live under `dashboard-react/src/components/common/`;
Steward proposal/prompt surfaces and integration cards live under `components/steward/`
and `components/integrations/`. Select Night or Noon Ridge in the existing Storybook
toolbar. `Inventory` stories cover connected components with fictional responses.
`.storybook/fixtures.tsx` isolates Redux and intercepts API traffic, rejecting mutations
and unprovided observations. Do not replace these fixtures with a real cluster URL.
Run `npm run lint`, `npx tsc -b`, `npm test`, `npm run build`, and
`npx vitest run --project storybook` from `dashboard-react` when changing the gallery.

### Documentation screenshots

Capture a running dashboard using its actual cluster state. Set the target
explicitly; the script opens fresh browser contexts and does not reuse login
credentials or saved conversations:

```bash
SKULK_DOCS_URL=http://localhost:52415 node scripts/capture_docs_screenshots.mjs
```

The script refreshes desktop and phone captures under `website/docs/imgs/`. It
blocks non-read HTTP requests and uses only navigation, theme, and panel controls;
it does not submit chat, modify configuration, or manage models. It fails on page
errors or attempted non-read requests. Use a target the operator has authorized
for documentation capture and inspect every image for exposed credentials,
clipping, overlays, and incomplete loading before committing. Captions should
identify actual state at capture time; do not replace observed state with fixture
data. Native operator-app screenshots must come from the app separately.

The read-only script captures the pairing form but never generates an invitation.
For an operator-authorized screenshot of the generated QR screen, create a
short-lived invitation, capture it, and immediately revoke that same invitation.
Verify its revoked state before publishing the image and caption it as unusable
for pairing. Do not publish an active pairing code.


Native image wheel packaging lives in `packaging/skulk-stable-diffusion-cpp/`
and is assembled by `scripts/build_stable_diffusion_cpp_wheel.py` from pinned
source with the recorded lifecycle patch. Model placement never compiles native
source. GPU qualification and append-only artifact publication are required
before a package is added to the on-demand manifest.
Linux Vulkan builds use the SHA-256-pinned LunarG 1.4.350.0 SDK rather than an
unavailable Ubuntu 22.04 `glslc` package. The assembler records enabled x86 CPU
helper instructions in the descriptor and native build manifest; installable
package discovery and binary probing require the host to support those flags.
The wheel carries its Vulkan loader and copyright notice, while the GPU driver
remains an operating-system dependency.

The native image candidate build workflow covers Metal ARM64, CUDA ARM64/x86_64,
Vulkan x86_64 and ROCm x86_64. Linux compiler images are digest-pinned; CUDA
embeds runtime/BLAS with an external driver, Vulkan bundles its loader, and the
ROCm candidate records runtime libraries plus gfx942 code objects. Builds retain
component notices and nested payload hashes and remain unqualified until exact
hardware/model, loader and lifecycle gates pass. See
`packaging/skulk-stable-diffusion-cpp/README.md`.

Managed native image build identities include the executable and bundled runtime
file digests. Probes verify these bytes before execution and select the managed
library/code-object paths rather than inherited SDK overrides. Wheel descriptors
carry exact archive and expanded sizes, bounded at 3 GiB and 8 GiB respectively;
installation checks staging space for both plus a 1 GiB reserve. Legacy candidate
packages retain the earlier executable identity and conservative size defaults.

Native image engine candidates are built by `stable-diffusion-cpp-wheel`.
After hardware qualification, its manual publication dispatch selects exact
filename/SHA-256 pairs from a successful build run and verifies their provenance
before uploading them to the append-only Foxlight index. Publication does not
establish model/device support; maintain the separate qualification evidence and
private engine ledger. The promotion verifier's tests live under `scripts/tests/`.


Managed vLLM packaging lives in `packaging/skulk-vllm-runtime/`: complete hashed
Python 3.12 locks for CUDA x86/ARM and ROCm x86. The deterministic assembler
`scripts/build_vllm_runtime_wheel.py` builds recipe wheels and verifies unmodified
upstream wheel mirrors. `.github/workflows/vllm-runtime-wheel.yml` attests candidate
artifacts and promotes the exact selected bytes. A lock change needs a new recipe
version, updated manifest digests and a private wheel ledger entry. Test provisioning
failure/retry, policy, cache restart and representative GPU execution before
advancing the managed default. Never install vLLM into Skulk's Python environment.


### Comfy workflow extension wheels

`packaging/skulk-comfy-ltx/` holds the independently typed trusted node package and
narrow stubs for the pinned Comfy API. `scripts/build_comfy_ltx_wheel.py` packages
only its explicit reviewed source/license file set; source symlinks, extra modules
and overwriting an existing wheel are refused. Run the package's strict type
project with the selected Python 3.13 interpreter and the pinned Comfy checkout at
`.runtime/comfy`. Its numerical checker compares candidate wheel code to pinned
upstream functions without model weights. Run `uv run pytest packaging/skulk-comfy-ltx/tests` for the source-preservation and causal-clock contracts. Temporal mask checks evaluate the actual pinned upstream patchifiers and `TemporalRegionMask`, independently of the owned implementation. Relay checks evaluate pinned attention, grid, conditioning and object-patch methods on bounded tensors, including an existing attention override, method restoration, and the actual Comfy interrupt/consume/recovery path between query chunks. The candidate workflow invokes the complete numerical check with `uv run python -m scripts.check_comfy_ltx_reference` and explicit reference, wheel and output paths. A new feature must update the explicit wheel source set, required installation members and startup node schema, while retaining older issued feature contracts.

The `comfy-ltx-wheel` workflow builds twice, retains the numerical receipt and
attests candidate bytes. Its explicit publication leg verifies the selected
successful run, wheel digest and source-bound attestation, then promotes those
same bytes to the append-only Foxlight index. Add an issued descriptor only after
owned-URL read-back verification. Runtime model requests never resolve packages
or install loose custom-node source.

Inpainting numerical checks additionally require a checkout of
`Lightricks/ComfyUI-LTXVideo` containing immutable revision
`44c8a36b7c31ee00b4271daed11dc2a4aa481140`, supplied as
`--ltx-comfy-source`. The checker selects hash-bound native numerical methods
without initializing the plugin or loading weights. It compares green context,
spatial masks, Laplacian blending and encoded source-audio token layout. The
macOS candidate job installs its pinned Kornia oracle dependency through
`uv sync --frozen --group dev`; Linux base development does not install that
reference-only dependency. Run pyramid tests in that oracle environment or the
managed Comfy environment, which already provides Kornia. No new workflow may
be advertised until its complete runner contract and issued wheel are ready;
these tensor checks alone do not qualify a hardware class or model render.

Native music preparation regressions use the original sealed-byte verifier with
synthetic non-executable interpreters and controlled execution observations:
`uv run pytest src/skulk/provisioning/tests/test_ace_step_runtime.py
src/skulk/provisioning/tests/test_ace_step_manager.py`. Their GPU cases verify
profile/custody/lifetime policy, not accelerator or full-model qualification.
Keep the existing Demucs cache/manager tests in the same focused gate when
changing their shared native preparation substrate.
