---
id: model-cards
title: Model Cards
sidebar_position: 4
---

<!-- Copyright 2025 Foxlight Foundation -->

Model cards are Skulk's durable source of truth for model metadata.

They are how Skulk knows things like:

- what a model is called
- what task types it supports
- how large it is for placement and download planning
- whether it supports tensor sharding
- whether it has vision support
- whether it declares advanced model-specific behavior

## What Model Cards Do

Model cards sit at the boundary between static metadata and runtime behavior.

The [model/engine compatibility contract](engine-compatibility.md) separates
artifact/model facts, actual engine requirements and scoped qualification evidence.
Compatible untested hardware remains eligible. Cards supply selected artifact
sizes and cache geometry; the actual engine, effective weight/cache quantization,
workload and live resources determine a configuration's memory fit. A reference
measurement is not a universal minimum. Weight and cache quantization are separate
settings, and placement/worker estimates must agree on the settings actually used.

They drive:

- placement and memory calculations
- model browsing in the API and dashboard
- custom model registration
- exact pre-publication qualification without claiming registry trust
- modality hints such as vision
- advanced capability declarations for model-specific runtime behavior

## Where They Live

Skulk's current supported catalog comes from the TUF-verified external registry
at `registry.foxlight.ai`. A registry card represents one exact selectable
artifact—one quant or selected file—and carries an immutable card ID and signed
snapshot provenance. Registry refreshes do not require a Skulk release.

An authenticated operator may also install a complete pinned card through
`POST /models/add-card`. Skulk preserves its artifact bundle but strips every
signed-registry trust claim and stores it as a custom card. This lets the model
registry exercise an exact candidate on real hardware before publication while
keeping unsigned qualification separate from signed publication. Explicit
operator addition is the repository-code authorization boundary for executable
custom cards; qualification credentials do not grant that wider authority.
Headless qualification may use a dedicated
`SKULK_EXACT_CARD_QUALIFICATION_TOKEN` bearer for only the temporary install and
cleanup operations. The token does not approve repository code and does not
grant any wider operator or inference scope. Skulk requires the immutable source
revision and immutable pins for every external companion repository, assigns a
durable `qualification_only` marker only to service-authenticated installs, and
refuses to replace or remove any pre-existing non-qualification card through
this service credential. The elected master rechecks that ownership at its
serialized command-ordering boundary, closing races between different API
nodes. Success additionally requires local persistence of the indexed event
carrying that exact command ID and visibility of the exact card, so a cached
identical card cannot acknowledge a new qualification request.
Cleanup waits for its own indexed delete acknowledgement. Downloaded bytes and
their installed record remain available for later signed adoption, while the
`qualification_only` sidecar is deliberately excluded from catalog projection
once its lifecycle-owned custom card has been removed.
The qualification worker also sends the candidate's `artifact_bundle_id` to
the store download endpoint. Both the API node and canonical store verify that
identity, so a changed alias cannot redirect qualification to different bytes.

The signed catalog also carries open `architecture` and `capability_claims`
metadata beside the immutable card. Claims describe intrinsic model behavior
and selected-artifact completeness without asserting that Skulk can serve the
capability today. A separately signed engine-support matrix records exact
engine-build compatibility; neither discovery agents nor mutable card fields
can turn a claim into placement permission. Empirical load and feature
qualification is bound to the exact immutable card it tested. An explicit
artifact-scoped `incomplete` claim blocks matrix-derived placement for that
capability even when the base model advertises it.

Registry envelope v2 can additionally carry an `artifact_bundle`: a strict,
content-derived description of one complete executable artifact. It pins an
optional repository-relative loader root and the exact required files, sizes,
and upstream object identities. This lets several independently loadable quants
share one Hugging Face repository and revision without collapsing into one
card. Existing v1 cards remain valid and retain their historical download
behavior.

Complete canonical and staged artifacts retain their full effective card and
hashed manifest beside the bytes in `.skulk/installed-card.json`. These
installed cards load before registry access, remain usable indefinitely while
their artifact is complete, and keep an older installed generation active until
a replacement has transferred and verified atomically.

Skulk ships no model cards. When a model is downloaded, so is its card. A
node's catalog has three sources: signed registry cards (from the registry, or
from its verified cache for up to 30 days during an outage), the installed
cards of its downloaded models (including detached records for models under a
read-only model root), and custom cards. Installed cards stay local and have no
expiry, so they keep working offline.

When neither the registry nor an acceptable cache is available, Skulk reads the
last verified registry catalog cached on the node without its age limit. It
uses that cache only to associate legacy installed artifacts that predate card
records with their signed card; an associated artifact gains its own card
record and is then listed. The cached catalog is never listed or placed from by itself.
A node without internet access fails its registry refresh like any other
outage: for up to 30 days it keeps the verified cached catalog, and after that,
or with no cache at all, its catalog is the installed and custom cards. Its last
verified engine-support list stays in use either way, so installed models that
an installed add-on engine serves keep launching.

A node that has never reached the registry and has no installed model and no
custom card has an empty catalog. It logs a warning that names the cause and
the remedies: connect once, copy a model directory together with its
`.skulk/installed-card.json`, or add a custom card.

Curated cards are maintained in the model registry's seed,
[`foxlight-model-registry/seed/cards`](https://github.com/Foxlight-Foundation/foxlight-model-registry/tree/main/seed/cards).
Card edits go there, never into Skulk.

Custom cards are stored under the user data directory and synced through the
cluster event flow. They are operator-owned and retain final precedence over
registry and installed cards for the same `model_id`. Deleting a custom card
restores the signed or installed card for that `model_id`, or removes the
model from the catalog when neither exists.

## The card interface (source of truth)

The authoritative definition of the model-card interface is the `ModelCard`
type in
[`src/skulk/shared/models/model_cards.py`](https://github.com/Foxlight-Foundation/Skulk/tree/dev/src/skulk/shared/models/model_cards.py).
Every field is documented in that model, and the exhaustive, always-current field
reference is the generated API schema (`ModelCard` and its nested
`PlacementCardConfig` / `RuntimeCapabilityCardConfig` / `VisionCardConfig` /
`ReasoningCardConfig` / `ModalitiesCardConfig` / `ToolingCardConfig` /
`AudioCardConfig` / `MusicCardConfig` / `VideoCardConfig` /
`LicenseCardConfig` / `ArtifactBundleConfig` / `ComponentInfo`) in the
[API reference](/api/skulk-api). This page is the curated
narrative; when in doubt about an exact field, the schema is canonical.

Cards are camelCase on the wire and strict (unknown fields are rejected), so every
node in a cluster must run the same Skulk version.

The registry validates the persisted card body against its own strict schema
before signing it. Its [model-card contract](https://github.com/Foxlight-Foundation/foxlight-model-registry/blob/main/docs/model-cards.md)
maps field groups and publication evidence. When a card section changes, update
both schema readers and both guides before publishing cards that use it.

| Card surface | Source of truth | Runtime meaning |
| --- | --- | --- |
| Identity and bytes | `model_id`, `source_repository`, `source_revision`, `gguf_file`, `artifact_bundle` | One selected artifact and complete pinned download. |
| Intrinsic behavior | `tasks` and typed sections such as `[audio]`, `[music]`, and `[video]` | What the selected model can do and which request fields it accepts. |
| Compatibility | `[placement]` and separate signed engine-support claims | Candidate backends and exact qualified model/build/hardware combinations. |
| Live admission | `NodeResources.engine_builds`, hardware facts, and Skulk runner limits | Whether a particular node is ready to serve the card now. |

A valid artifact card is not by itself a live placement claim. The engine
package, model weights, signed support decision, and current node resources
remain separate truths.

## Core Fields

### Identity and size

- `model_id`
  - selectable artifact alias; legacy and custom cards normally use the Hugging Face repository id, while registry cards may give two exact files or quants from one repository different aliases
- `source_repository`
  - optional upstream Hugging Face repository containing the bytes; defaults to `model_id` and is set by the registry when the selectable alias differs from the byte origin
- `storage_size`
  - total model size used for store/download/placement planning
- `n_layers`
  - number of transformer layers used for pipeline sharding
- `hidden_size`
  - hidden dimension used for placement and compatibility checks
- `num_key_value_heads`
  - optional KV head count for tensor compatibility decisions
- `gguf_file`
  - for GGUF models, including music: the exact repository-relative weights file selected by the card (the selected quant's first shard for text GGUF); `null` for safetensors/MLX cards
- `source_revision`
  - optional full Hugging Face commit hash for the qualified model artifacts; when set, metadata, store downloads, direct downloads, and worker staging all use that immutable revision instead of the repository's mutable `main` branch
- `artifact_bundle`
  - optional signed v2 manifest for one exact executable artifact: `root`,
    `files` (repository-relative `path`, `size_bytes`, and optional immutable
    `object_id`), content-derived `bundle_id`, and `download_size`
  - `sha256:<digest>` identifies raw file bytes; `git-sha1:<digest>` identifies
    a Git blob with its size-prefixed header. They are different hashes of the
    same content, not interchangeable digest strings. Skulk verifies the signed
    identity even when Hub metadata uses the other supported algorithm
  - signed v2 cards require this manifest to be internally consistent. Paths
    are canonical POSIX-relative paths and cannot escape the repository or the
    declared artifact root
  - the loader runs from `root` when set, while file paths such as `gguf_file`
    remain repository-relative for compatibility
- `components`
  - for multi-component models (such as a diffusion stack): the per-component weight layout; `null` for a single-weights model

### Runtime and placement

- `supports_tensor`
  - whether tensor-style placement is allowed (GGUF/llama.cpp cards set this `false`)
- `tasks`
  - supported task families such as `TextGeneration`, `TextEmbedding`, image tasks, `TextToSpeech`, `SpeechToText`, `SpeechTranslation`, or `TextToMusic`
- `trust_remote_code`
  - whether the artifact requires repository-supplied Python; signed publication authorizes the exact immutable registry card regardless of provenance
  - explicitly adding an external model authorizes its pinned card, and an omitted Hugging Face revision is resolved to one immutable commit before the card is created; an installed card without a registry identity, recorded from a card an earlier Skulk release shipped, stays authorized by that release
  - legacy executable custom cards that predate immutable revision pinning fail closed and must be re-added through the operator flow; an absent revision can never silently authorize mutable `main`
  - ordinary catalog reads and placement requests never fetch or persist an unknown Hub card; callers must use an authenticated add flow first, and exact-placement payloads must match that effective catalog card completely
  - a card with an `artifact_bundle` that lists no Python file runs no repository code, whatever this field says, so an engine cannot fetch any online at launch; the one exception is an image processor from a separate `processor_repo`, which the card names and pins itself and which may bring its own code
  - this field controls the loader's repository-code behavior, not a second operator approval ceremony; artifact identity and immutable revision checks still fail closed
- `uses_cfg`
  - whether the model uses classifier-free guidance (relevant to some image/diffusion models)
- `generator_revision`
  - optional version of the card generator used to produce a curated card; it is metadata about card production, not a mutable model revision
- `min_skulk_version`
  - optional oldest Skulk release that can serve the card, a plain release such as `"2.5.0"`; set it when the card depends on engine or runner behavior that release added
  - a node below the floor skips the card wherever it loads it (signed registry, installed record, custom file) with one warning, and `POST /models/add-card` refuses it; builds older than the field skip it as vocabulary they do not know, so a floored card never reaches a release that cannot serve it
  - a floor only, never a ceiling: newer releases always serve the card; pre-releases and development builds count as their release

### Catalog metadata

- `registry_card_id` / `registry_snapshot_id` / `registry_provenance`
  - provenance is signed catalog metadata (`foxlight`, `agent`, or `community`)
    and is deliberately excluded from the content-derived card identity
  - runtime provenance attached by the verified external catalog; these are absent from custom cards and from installed cards without a registry identity
- `registry_architecture` / `registry_capability_claims`
  - signed intrinsic architecture and model/artifact capability evidence from
    the registry envelope; persisted into installed sidecars for air-gapped use
  - these fields do not declare present-day Skulk compatibility. Placement may
    expand only from a separate exact signed engine/build support decision.

- `family`
  - coarse family label such as `gemma`, `qwen`, `deepseek`
- `quantization`
  - human-facing quantization label
- `base_model`
  - display-friendly base model name
- `context_length`
  - advertised context length if known
- `capabilities`
  - coarse capability list such as `text`, `vision`, `thinking`, `embedding`, `tts`, or `stt`

These coarse capabilities remain useful for browsing, badges, and basic compatibility, but they are not expressive enough for model-specific runtime behavior on their own.

## Vision Section

`[vision]` is the existing structured section for multimodal text-generation models.

Fields include:

- `image_token_id`
  - token used to represent image slots in prompt tokenization
- `model_type`
  - MLX-VLM model family identifier such as `gemma4`
- `weights_repo`
  - optional alternate weights repository for the vision tower
- `weights_revision`
  - full immutable commit for a separate `weights_repo`; required for signed-registry cards
- `image_token`
  - optional literal image token string
- `processor_repo`
  - optional alternate processor repository
- `processor_revision`
  - full immutable commit for a separate `processor_repo`; required for
    signed-registry cards because processor loaders may execute repository Python
- `boi_token_id`
  - optional begin-of-image token id
- `eoi_token_id`
  - optional end-of-image token id
- `projector_file`
  - exact repository-relative GGUF multimodal projector selected for served
    vision; when present, `gguf_file` and a full immutable `source_revision`
    are also required
- `projector_size`
  - exact positive byte size of `projector_file` at `source_revision`; it must
    appear together with `projector_file`

Legacy GGUF vision cards without an exact projector pin remain loadable through
the in-process `llama_cpp` path. `llama_server` becomes eligible only when both
projector fields are present, so the served runner never guesses among upstream
projector variants.

## Placement Section

`[placement]` declares where a model is allowed to run and which backend is
preferred. It is what the planner reads to route a model to suitable nodes, and
it is how a heterogeneous cluster keeps each model on hardware that can run it.

Backends are named `<engine>-<compute>` tags (for example `mlx-metal`,
`llama_cpp-vulkan`, `llama_cpp-rocm`, `llama_cpp-cpu`). The engine selects the
worker runner; the compute names the accelerator. A bare engine tag (e.g. `mlx`)
is also valid vocabulary: nodes advertise it alongside their compound tags, so a
card written against the original `{"mlx"}` set keeps matching.

- `compatible_backends`
  - the declared engines/backends, optionally expanded by upstream architecture/engine compatibility mappings, then filtered by actual node/package and runner requirements. Qualification coverage does not restrict this set. The planner excludes nodes that match no effective backend. The default is `{"mlx"}` (so an unannotated card stays on MLX nodes); a GGUF card lists the llama.cpp tags. This keeps MLX artifacts on nodes with MLX support and GGUF artifacts on a compatible GGUF engine; the artifact format does not by itself exclude a Mac.
- `backend_preference`
  - the soft score: an ordered list of preferred tags. When several compatible nodes qualify, the planner prefers the node whose backend ranks earliest, with graceful fallback to the rest. This lets a card say "fastest on Vulkan, but ROCm is fine."
- `min_vram_gib`
  - legacy reference accelerator-memory figure; actual engine/workload estimates determine fit, rather than a universal eligibility minimum.
- `max_context_tokens`
  - optional cap on the admission context for this model, independent of the model's trained context length.
- `max_pipeline_split_layer`
  - optional largest layer boundary where a later pipeline rank may begin. Use it when a model's tail reuses KV from earlier concrete layers; the planner shifts proportional boundaries left as needed and reruns normal per-node memory checks so the final rank owns every producer it consumes.

## Extended Capability Sections

Skulk now supports optional structured sections that declare refined model behavior.

Existing cards do **not** need these sections. If they are absent, Skulk falls back to generic behavior.

### `[reasoning]`

Declares advanced reasoning behavior:

- `supports_toggle`
  - whether thinking/reasoning can be explicitly enabled or disabled
- `supports_budget`
  - whether the model supports a reasoning budget control
- `format`
  - reasoning marker format such as `channel_delimited` or `token_delimited`
- `default_effort`
  - reasoning effort used when thinking is enabled without an explicit effort
- `disabled_effort`
  - reasoning effort used when thinking is explicitly disabled
- `effort_levels`
  - the reasoning efforts the model's chat template accepts while thinking, lowest first. Set it for a model that takes only part of Skulk's scale (`minimal`, `low`, `medium`, `high`, `xhigh`) and refuses the rest. A request for any other effort is served at the lowest accepted level at or above it, or at the highest accepted level when it asks for more than the model has. Absent means every effort is passed through unchanged.
- `preserve_in_history`
  - whether earlier assistant turns keep their reasoning in the conversation the model sees. Set it to `true` for a model trained that way. Absent or `false` keeps earlier reasoning out of the prompt, which is the default for every card. The `llama_server` engine reads it to start the server with `--reasoning-preserve`; the other engines leave the template's own default.

Qwen 4 needs neither field written out: Skulk recognizes the family by model id and applies `effort_levels = ["low", "high", "xhigh"]`, a default effort of `high` and `preserve_in_history = true`. So `minimal` is served as `low` and `medium` as `high`. A card's own `[reasoning]` values override the family default.

### `[modalities]`

Declares refined modality support:

- `supports_audio_input`
  - whether the model supports audio input
- `supports_native_multimodal`
  - whether the model uses a native multimodal path rather than generic text-only prompting

### `[audio]`

Declares speech serving metadata for TTS and STT models:

- `kind`
  - `tts` for text-to-speech or `stt` for speech-to-text
- `default_response_format`
  - default encoded audio format for TTS, such as `mp3`
- `response_formats`
  - encoded audio formats the model can produce, such as `mp3`, `wav`, `flac`, `ogg`, or `opus`
- `supports_streaming`
  - whether the model can stream partial speech or transcription output; keep
    this false until the Skulk runtime has validated the model/backend path
- `supports_realtime`
  - whether the model exposes a realtime audio session interface
- `supports_voice_listing`
  - whether voices can be enumerated by the serving API
- `voices`
  - stable model-native or bundled-reference identifiers returned by
    `GET /v1/audio/voices`; this
    requires `kind = "tts"` and `supports_voice_listing = true`
- `voice_catalog`
  - optional ordered metadata for every identifier in `voices`; each entry
    carries the same `id`, a display `name`, and ordered BCP 47
    `preferred_languages` used by clients for deterministic language matching;
    `reference_profile` names a checksummed profile under
    `resources/speech_reference_voices/` when the voice is reference-conditioned
- `default_voice`
  - stable voice used when a TTS request omits `voice`; it must appear in
    `voices`
- `supports_reference_audio`
  - whether managed reference audio can condition the voice
- `supports_translation`
  - whether speech-to-English translation is supported through the
    standard `/v1/audio/translations` route
- `sample_rates`
  - supported input or output sample rates in hertz

For stable TTS streaming, `audio.supports_streaming = true` is the model-side
eligibility gate; the model must also be mounted and ready.

For realtime STT, both `supports_streaming = true` and
`supports_realtime = true` are necessary but not sufficient. The API must have
reachable ready single-host capacity and use a model whose upstream runtime
exposes a true incremental streaming session. The registry's
`mlx-community/Voxtral-Mini-4B-Realtime-2602-4bit` card is the first validated
contract candidate. Batch Parakeet and Whisper cards deliberately keep both
flags false.

### `[music]`

Declares music model truth, separate from speech `[audio]`. GGUF music cards
have `tasks = ["TextToMusic"]` as their sole task and a complete
`artifact_bundle`. Native ACE base cards declare both `TextToMusic` and
`MusicEditing`, with the component contract below. The registry derives `music.generate` from that task; it does not
classify every upstream `text-to-audio` repository as music.

- `family`
  - `minimax_music3` or `ace_step_1_5`; the music adapter uses this typed value
    to translate Skulk's request into family-specific engine options. The
    top-level `family` is a separate coarse model label.
- `lyrics`
  - `required`, `optional`, or `unsupported`; MiniMax Music 3 requires lyrics.
- `min_seconds` / `max_seconds`
  - positive accepted generation targets with `min_seconds <= max_seconds <= 120`.
    A target is a request budget, not a promise of exact WAV duration.
- `language_model_gguf` / `rvq_depth_decoder_gguf` /
  `flow_transformer_gguf`
  - the three MiniMax GGUF components selected by this exact card. Their paths
    are relative to the bundle's loader root, have matching component roles,
    and must occur in the bundle. ACE-Step does not use these fields.

MiniMax's selected language model is also the card's `gguf_file`. Its bundle
contains that model, the selected RVQ decoder and flow transformer, plus the
required conditioner, vocoder, tokenizer, and configuration files. ACE-Step GGUF
selects one GGUF as `gguf_file`; its bundle contains only that file. See the
registry's complete [MiniMax Q4](https://github.com/Foxlight-Foundation/foxlight-model-registry/blob/main/seed/cards/music_model_cards/audio-cpp--MiniMax-Music3-GGUF-Q4.toml)
and [ACE-Step Turbo BF16](https://github.com/Foxlight-Foundation/foxlight-model-registry/blob/main/seed/cards/music_model_cards/audio-cpp--ACE-Step1.5-Turbo-BF16.toml)
cards for exact component identities and sizes. Each other quant or selected
variant requires its own card.

GGUF music cards declare `placement.compatible_backends = ["audio_cpp"]`. Placement
resolves an available concrete `audio_cpp-cpu`, `audio_cpp-metal`,
`audio_cpp-vulkan`, `audio_cpp-cuda` or `audio_cpp-rocm` lane. First-use preparation
can install a compatible engine; its ready probe and actual package requirements
establish runtime availability. Managed CUDA packages retain their compiled SM
requirements and current single-device binding limitation. Qualification records
are scoped observations, not prerequisites for loading or publication. The
[Strix Vulkan qualification record](audio-cpp-strix-qualification.md) reports one
tested configuration without excluding other compatible hardware.

### `[music.native]`

Native ACE-Step 1.5 base uses **safetensors**, independently of audio.cpp's
Turbo GGUF. The reader preserves its intrinsic generation and editing truth;
this metadata does not assert that a native runner or editing endpoint is
available. Current audio.cpp and MLX runners cannot load this selection.
Master placement and manual/legacy worker startup refuse that mismatch.
Downloads group all selected files by immutable repository/revision. A shared
text-encoder/autoencoder source is one required `music_component` transaction;
components mirrored into the primary source are included in its base transfer.
Installed records bind each complete source to its sizes and object pins. Offline
completeness requires every source, its revision marker and installed record;
a cached primary bundle alone is never considered download-complete. Preservation
exports and restores this complete closure while retaining each role's loader
root. Downloaded bytes do not advertise a ready engine or enable placement.

| Field | Meaning |
| --- | --- |
| `variant` | `base`; Turbo is not admitted as a native lego checkpoint. |
| `sample_rate` / `audio_channels` | Native output geometry, 48,000 Hz / stereo. |
| `editing_modes` | Unique closed values `add_part`, `repaint`, `continue`. Continue means temporal outpainting, not native track completion. |
| `part_classes` | Unique native track classes: `woodwinds`, `brass`, `fx`, `synth`, `strings`, `percussion`, `keyboard`, `guitar`, `bass`, `drums`, `backing_vocals`, `vocals`. Finer instrumentation belongs in the prompt. |
| `text_encoder` / `autoencoder` | Each has its own `repo`, immutable 40-character `revision`, `license`, and complete `artifact_bundle`. |
| `tensor_layouts` | Optional all-three-role serialized tensor facts. Does not prescribe loaded precision, peak RAM or hardware qualification. |

When `tensor_layouts` is present, it contains exactly `base`, `text_encoder` and
`autoencoder`. Each role describes its one selected safetensors object:

| Role field | Contract |
| --- | --- |
| `header_bytes` | Complete prefix size, including its eight-byte little-endian length word; 10 bytes through 8 MiB. |
| `header_sha256` | Lowercase SHA-256 of that exact prefix, including original JSON whitespace/padding. |
| `dtypes` | One through twenty unique scalar groups, each with `dtype`, positive `tensor_count`, and nonnegative logical `element_count`. |

Scalar names follow the pinned Safetensors format: `BOOL`, `F4`, `F6_E2M3`,
`F6_E3M2`, `U8`, `I8`, `F8_E5M2`, `F8_E4M3`, `F8_E8M0`, `I16`, `U16`,
`F16`, `BF16`, `I32`, `U32`, `F32`, `C64`, `F64`, `I64`, `U64`.
Complete groups must be byte-aligned and their serialized bytes plus the header
must equal the exact selected object's size. Header projection rejects duplicate
keys, invalid shapes, unindexed tails, holes and overlaps; it does not checksum
the tensor body. The worker separately verifies every complete selected object
and compares its actual header facts before loading.

Omitting the section preserves historical card serialization and identities.
Adding it changes declarative metadata without changing model files or granting
an engine/hardware support permission. Runtime policy binds actual library-probed
component precision independently. For example, BF16 checkpoint state expands
when the selected loader uses FP32. Integer, packed and complex buffer/casting
semantics remain explicit memory-estimation unknowns. Even a complete floating
state projection excludes initialized buffers, libraries, loading copies and
inference workspace; it is not a peak-memory admission threshold.

The primary bundle contains only `config.json`, `model.safetensors` and
`silence_latent.pt`. The 24-layer / 2048-wide base geometry must match the
card. The text-encoder bundle contains its model, config, tokenizer and
supporting vocabulary/template files; the autoencoder contains config and
safetensors weights. All files require positive byte sizes and immutable
object identities; tensor/latent weights require SHA-256. Each bundle keeps
its own canonical source-relative loader root. Mirrors may use different
roots without changing component roles. Components sharing a repository pin
the same revision. `storage_size` includes all three complete selections.

External native data sources use a deterministic `skulk-native/<digest>` cache
alias. The digest binds the source repository, immutable revision and complete
grouped file selection. Identical encoder/VAE data can serve different cards;
different selections at one commit have independent transfers and directories.
The alias conveys no model-code trust. Each owning card retains its own signed
identity, loader roots, licenses and execution policy. Existing repository-only
caches remain readable only when their recorded complete selection matches.
For roles sharing the primary repository, the physical transfer generation binds
the entire source group, while the card's primary bundle and loader root retain
their original meaning. Explicit bundle members remain selected even under
legacy `original/` or `metal/` repository prefixes; unrelated files stay excluded.

Repository-supplied Python is excluded from these file sets, and
`trust_remote_code` must be false: the separately pinned engine package owns
its reviewed implementation. No language-model planner checkpoint is implied
by this profile. Existing GGUF card serialization omits `music.native`
entirely, preserving installed identities. `/v1/models` projects the native
variant, geometry, editing modes and part classes separately from readiness.

### `[separation]`

Native source separation uses `tasks = ["AudioSeparation"]` and a typed
`[separation]` section. The initial `htdemucs` profile declares only this task,
with no speech `[audio]` or generation `[music]` section. Its ordered stems are
`drums`, `bass`, `other`, and `vocals`, each natively stereo at 44,100 Hz.
The registry derives `audio.separate` only from this explicit task; a generic
upstream audio pipeline tag does not establish source separation.

| Field | Model truth |
| --- | --- |
| `family` | `htdemucs` |
| `stems` | The exact ordered native four-role list above |
| `sample_rate`, `audio_channels` | 44,100 Hz and two channels per stem |
| `weights_file` | Canonical relative `.safetensors` path beneath the artifact loader root |
| `encoder_depth` | Actual hybrid encoder depth |
| `transformer_layers_per_branch`, `transformer_channels` | Actual per-branch transformer depth and width; top-level `n_layers` and `hidden_size` must match |
| `trained_segment_seconds` | Positive finite training window, independent of source duration and requested split size |

The inspected HTDemucs artifact has encoder depth four, five transformer layers
per branch at width 512, and a 7.8-second trained window. Its exact artifact
bundle contains only the selected safetensors object with its SHA-256 identity;
`storage_size.in_bytes` equals the bundle's complete download size. Weights are
a separate download from the engine runtime. The section does not choose a
device, precision policy, split size, overlap, shifts or export encoding, and
does not declare a ready model. These remain serving/admission contracts.
`/v1/models` exposes this typed metadata as `separation`.

### `[video]`

Declares audio-video generation truth independently of an engine. `modes`
contains `t2va`, `fl2va`, or `ref2va`, and the card's video tasks must match
those modes. Duration bounds, `fps`, frame-grid and canvas multiples, aspect
ratios, pixel limits, and sampling defaults constrain requests. `audio_output`
requires `audio_sample_rate` and `audio_channels`. `ref2va` requires typed
`reference_limits`. `companions` pin adapters, patches, embeddings, or graph
templates to their source revision and declared modes. Source-audio conditioning
and editing require at least one aggregate reference-file slot: `max_files = 0`
is invalid for either feature, while an omitted bound or a positive limit is
valid. For a selected `artifact_bundle`, local `latent_upscaler`, `duration_head`
and `video_decoder` companions must name an exact manifest path. A declared
companion size must match that file, and an explicit local revision must match
`source_revision`. Naming the base artifact repository explicitly follows the
same rule. Independently pinned external repositories retain separate download
transactions; legacy repository-wide cards do not gain a bundle requirement.
These are artifact/input consistency checks, independent of GPU qualification.
The generated
`VideoCardConfig` schema in the [API reference](/api/skulk-api) lists every
field and its type.

### `[license]`

Records operator-facing `name`, optional `url`, `spdx_id`, `notice`, and
`display_name`. These facts help an operator review the selected artifact's
terms and attribution. Skulk does not enforce license conditions at download
or placement time.

### `[tooling]`

Declares tool-calling behavior:

- `supports_tool_calling`
  - whether tool calling is supported
- `builtin_tools`
  - optional list of builtin platform tool contracts such as `web_search`, `open_url`, or `extract_page`
- `tool_call_format`
  - expected tool-call output format such as `generic`, `gemma4`, `gpt_oss`, `dsml`, or `atem` (Muse Glimmer's `<atem:function_calls>` markup)

### `[runtime]`

Declares runtime integration preferences:

- `video_memory_budget_bytes`
  - optional per-instance video working-set reservation in bytes for `mlx_video-metal` and `comfy` placements; raises, never lowers, the artifact estimate. Set it from a measured render at the card's largest accepted request. Use a larger reservation for larger canvases or timelines, then recreate the placement. Both placement and the worker require live capacity for it. The MLX video renderer also checks each request's workspace against it; Comfy does not check per request, so the budget must cover the largest request the card accepts. This is a resource setting, independent of GPU qualification. Omitting it preserves existing card authorization bytes and the automatic estimate.
- `prompt_renderer`
  - prompt renderer to use, such as `tokenizer`, `gemma4`, or `dsml`
- `output_parser`
  - output parser to use, such as `generic`, `gemma4`, `gpt_oss`, `deepseek_v32`, or `muse_glimmer` (the `to=self` / `to=user` / `to=<tool>` channel grammar)
- `metal_fast_synch`
  - per-model override for the MLX `MLX_METAL_FAST_SYNCH` flag; set to `false` for models that deadlock under FAST_SYNCH on the ring backend
- `mtp_heads`
  - set to `true` when the model has native MTP prediction heads available via sidecar; required alongside `mtp_sidecar_repo` to enable speculative decoding
- `mtp_max_depth`
  - maximum draft depth the MTP heads support; start at `1` for Apple Silicon (deeper values rarely amortize on Metal due to near-linear verify-pass scaling)
- `mtp_sidecar_repo`
  - Hugging Face repo ID containing the published `mtp.safetensors` sidecar (e.g. `"FoxlightAI/qwen3-5-9b-base-mtp"`); produced by SWP (Skulk Weights Publisher) from the original BF16 checkpoint
- `mtp_sidecar_revision`
  - full immutable commit for a separately hosted MTP sidecar; required for signed-registry cards
- `mtp_norm_convention`
  - how the MTP heads normalize hidden states (`zero_centered` or `actual_scale`); must match how the sidecar was produced
- `mtp_concat_order`
  - the order the MTP heads concatenate the embedding and hidden state (`embed_first` or `hidden_first`); must match the sidecar
- `speculative_multi_node`
  - set to `false` to forbid speculative decoding when the model is sharded across multiple nodes (it stays single-node speculative); the runner and the generation loop read this to make the same rank-symmetric decision
- `assistant_model_repo`
  - Hugging Face repo of a small companion model used as an external drafter for speculative decoding (the Gemma 4 path), as opposed to native MTP heads
- `assistant_model_revision`
  - full immutable commit for a separately hosted assistant; required for signed-registry cards

Separate `served_spec_draft_repo` and `vllm_spec_draft_repo` companions likewise
require `served_spec_draft_revision` and `vllm_spec_draft_revision`. A companion
in the base artifact repository inherits the card's `source_revision`.

## MTP Speculative Decoding

Some models include native multi-token prediction (MTP) heads baked into their checkpoint weights. Skulk uses these heads for speculative decoding: the MTP heads draft candidate tokens cheaply, a full forward pass verifies them, and accepted tokens are emitted in bulk, substantially increasing throughput with no accuracy loss.

### Why a sidecar

Standard quantization pipelines (including mlx-lm's `sanitize()`) strip `mtp.*` tensor keys at conversion time. The MLX-quantized checkpoint you download from Hugging Face typically does not contain MTP weights.

SWP solves this by re-extracting the `mtp.*` tensors from the original BF16 checkpoint, quantizing only those tensors, and publishing the result as `mtp.safetensors` to a dedicated sidecar repo on Hugging Face. This is the same pattern Skulk uses for vision encoder weights.

### How it works

When a model card declares `mtp_heads = true` and `mtp_sidecar_repo`, Skulk:

1. Downloads `mtp.safetensors` from the sidecar repo alongside the base model weights.
2. Loads the sidecar at model load time and makes the weights available to the runner.
3. Uses the MTP heads during generation for speculative decoding (on runners that support it).

If the sidecar is declared but the file is not found locally, Skulk logs a warning and continues with standard autoregressive generation.

### Models with native MTP heads

The registry cards that declare an MTP sidecar include the Qwen3.5 and Qwen3.6
quantizations:

- `mlx-community/Qwen3.5-2B-4bit`
- `mlx-community/Qwen3.5-9B-MLX-4bit`
- `mlx-community/Qwen3.5-27B-4bit`
- `mlx-community/Qwen3.6-27B-4bit`

Gemma 4 does **not** use native MTP heads; it uses an external drafter model (`assistant_model_repo`) for speculative decoding, which is a separate feature.

### Adding MTP to a card

```toml
[runtime]
mtp_heads = true
mtp_max_depth = 1
mtp_sidecar_repo = "FoxlightAI/qwen3-5-9b-base-mtp"
mtp_sidecar_revision = "06c840b3529f5695648807d993b1cb48b576a988"
```

The sidecar repo must be published by SWP before adding these fields. See the [SWP documentation](https://foxlight-foundation.github.io/skulk-weights-publisher/) for how sidecars are produced and published.

### Speculation on the served (GGUF) engine

The sidecar path above is MLX-only. GGUF cards that run under the served
`llama-server` engine declare speculation through a different set of `[runtime]`
fields: `served_spec_type`, `served_spec_n_max`, `served_spec_draft_repo`, and
`served_spec_draft_file`. See [Speculative Decoding](speculative-decoding) for
how those fields map to the served backend.

### Weights read from disk on demand

Some GGUF models carry a large lookup table whose rows are fetched by index
rather than multiplied as a whole. Qwen 4's n-gram embedding table is one: a
single 11.5 GB tensor, a third of the file. llama.cpp can read those rows from
disk as they are needed, but its default keeps the table in memory on a GPU
backend that cannot map files.

`served_lazy_weight_bytes` in `[runtime]` names the size of such weights in
bytes:

```toml
[runtime]
served_lazy_weight_bytes = 11520258048
```

With the field set, the `llama_server` engine starts the server with
`--lazy-mode on`, and memory admission for that engine leaves these bytes out of
the model's resident weights. `storage_size` stays the full download. The
saving is counted only for a shard whose resolved backend is a `llama_server`
lane, which is where the flag is passed; the in-process `llama_cpp` engine and
an unresolved backend count the whole file. Set it only for a table looked up
by row, with a measured speed on the engine. It must be smaller than
`storage_size` and requires `gguf_file`. Cards without the field are unchanged.

## Declarative vs Resolved

The model card is the **declarative** capability source.

At runtime, Skulk resolves the card plus tokenizer/model-family facts into a normalized execution profile. That resolved profile is what prompt rendering, reasoning defaults, and output parsing consume.

That gives Skulk three good properties:

- old cards remain valid
- advanced cards unlock refined behavior
- runtime code can rely on normalized values instead of ad hoc optional checks

## Resolution Precedence

When Skulk resolves a runtime capability profile, it uses this order:

1. explicit advanced model-card declarations
2. conservative family/model heuristics
3. generic fallback behavior

That means a custom or registry card can refine behavior without breaking old
cards that only declare coarse metadata.

## Extended Card Example

This is a minimal example of a custom card that opts into refined runtime
behavior:

```toml
model_id = "custom/gemma-compatible"
n_layers = 10
hidden_size = 1024
supports_tensor = false
tasks = ["TextGeneration"]
family = "gemma"
capabilities = ["text", "vision", "thinking"]

[storage_size]
in_bytes = 1073741824

[reasoning]
supports_toggle = true
format = "channel_delimited"
default_effort = "medium"
disabled_effort = "none"

[modalities]
supports_native_multimodal = true

[tooling]
tool_call_format = "gemma4"

[runtime]
prompt_renderer = "gemma4"
output_parser = "gemma4"
```

The card stays declarative. Skulk still resolves it into a normalized runtime
profile before execution code consumes it.

Speech cards use the same pattern:

```toml
model_id = "custom/kokoro-tts"
n_layers = 1
hidden_size = 1
supports_tensor = false
tasks = ["TextToSpeech"]
family = "kokoro"
capabilities = ["tts"]

[storage_size]
in_bytes = 1073741824

[placement]
compatible_backends = ["mlx_audio", "mlx_audio-metal"]
backend_preference = ["mlx_audio-metal", "mlx_audio"]

[audio]
kind = "tts"
default_response_format = "mp3"
response_formats = ["mp3", "wav"]
# Set true only after the Skulk runtime validates this model/backend streaming path.
supports_streaming = true
supports_realtime = false
supports_voice_listing = true
voices = ["serena", "ryan"]
default_voice = "ryan"
supports_reference_audio = false
sample_rates = [24000]

[[audio.voice_catalog]]
id = "serena"
name = "Serena"
preferred_languages = ["zh"]

[[audio.voice_catalog]]
id = "ryan"
name = "Ryan"
preferred_languages = ["en"]
```

For a reference-conditioned voice, the catalog ID and `reference_profile` must
match and the card must declare `supports_reference_audio = true`:

```toml
[[audio.voice_catalog]]
id = "angus"
name = "Angus"
preferred_languages = ["en"]
reference_profile = "angus"
```

The central profile manifest pins the local MP3 digest and exact transcript.
Model cards intentionally repeat the public voice order so API and dashboard
behavior remain explicit model truth; CI verifies the cloning cards among
Skulk's test fixtures against the central manifest.

## When to Extend a Card

Extend a card when:

- the model needs special prompt rendering
- the model uses a non-generic reasoning format
- the model supports modalities or controls that generic metadata cannot express
- the dashboard or API needs to expose richer behavior safely

For concrete examples, see [Model Capabilities](model-capabilities) and the per-family notes in [Model Behaviors](model-behaviors/gemma4).

## Native image cards

The optional `[image]` section describes a complete pinned image workload. Its
`family` selects `qwen_image_21`, `qwen_image_21_turbo`, `flux_2_klein_4b`,
`flux_3_klein`, `flux_3_klein_base`, `moss_image`, `z_image_turbo`, or `sdxl`. `TextToImage` is required; `ImageToImage` must agree
with a positive `max_reference_images`. These are intrinsic artifact facts;
engine support remains in the exact-build, artifact-bound signed matrix.

| Field | Contract |
| --- | --- |
| `components` | One source per unique role: `diffusion`, `vae`, `text_encoder`, and for Qwen editing `text_encoder_vision`; SDXL instead requires `model` and may add `vae`. MOSS additionally requires the external `tokenizer` role. Each source pins a repository, full commit, entry file and complete file list with sizes and immutable object IDs. |
| Component `tensor_format`, `parameter_count` | Optional intrinsic serialization and logical scalar geometry. Formats are `native` (default), `flux3_diffusers`, `modelopt_fp8`, `modelopt_nvfp4`. Non-native formats require a diffusion component and positive logical count. They describe downloaded weights, not guaranteed GPU execution precision. |
| `default_width`, `default_height`, `dimension_multiple`, `max_pixels` | Default canvas and accepted area/alignment bounds; each dimension is bounded at 4096. |
| `default_steps`, `default_guidance`, `fixed_sigmas` | Model sampling defaults and optional decreasing schedule with terminal zero. Turbo fixes eight steps, guidance 1 and its nine-value sigma grid. |
| `max_reference_images`, `supports_alpha` | Ordered reference limit (0–10) and model RGBA truth. Z-Image has no references; Klein/SDXL accept one. Runtime and media limits may be stricter. |

The selected `gguf_file` and root source must occur in the image components.
`storage_size.in_bytes` equals the deduplicated total of all component files;
shared paths cannot claim conflicting identities. Components may span separate
repositories, but no mutable revision, guessed companion or filename glob is
valid. Single-host execution is a runner policy rather than intrinsic card truth.
New strict fields require compatible registry and Skulk readers before publication.

Skulk verifies component revisions, sizes and immutable object IDs before native
load. Browsing a card does not install an engine: accepted placement selects an
eligible published package using actual ABI, CPU and compiled GPU requirements,
then preparation installs and probes it in an isolated cache. Qualification is
representative evidence and is not an installation or publication prerequisite. The runner repeats verification at load.
Operator-facing license metadata continues to describe the model's terms.


FLUX.3 Diffusers bundles are prepared locally with native tensor names while
preserving their dense bytes. ModelOpt FP8 retains channel scaling; estimates
reserve 16-bit fallback when the backend expands its weights. ModelOpt NVFP4 is
expanded to a verified local BF16 cache, so its smaller download does not imply
FP4 execution or FP4 resident memory. Preparation requires room for both the
original artifact and derived weights. A new reader must understand these fields;
older strict readers skip incompatible cards independently.

### SDXL UNet structure

Native SDXL cards declare `[image.unet_structure]`, with positive
`input_block_channels`, `middle_block_channels`, `output_block_channels` arrays
in checkpoint order and `input_channels`/`output_channels` for the boundary
convolutions. The selected SDXL base artifacts have nine input modules, three
middle modules and nine output modules, with maximum module output width 1280.
Their generic `n_layers` is 21 and `hidden_size` is 1280. These describe the
mixed UNet rather than a uniform transformer. The reader rejects declared
structure that disagrees with the generic dimensions; registry publication
additionally requires the explicit structure for SDXL. No text KV layout or
multi-node image support follows from this metadata.
