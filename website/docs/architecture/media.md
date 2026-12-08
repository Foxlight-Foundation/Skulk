---
id: media
title: Media
---

<!-- Copyright 2025 Foxlight Foundation -->

Media is everything Skulk serves that is not text: images, video and speech.
These requests differ from chat in two ways. Their inputs and outputs are
large files (reference clips, finished MP4s, microphone audio) that must never
pass through the master or the event log, and some of them take minutes, so a
caller cannot simply hold a request open. This page covers how a media request
becomes work, how its bytes travel, what the model card must declare, and the
job and streaming APIs callers use. Music, music editing and source separation
are on [Music and separation](./music-and-separation.md); how each media engine
is installed and launched is on [Built-in engines](./engines.md).

## How it works

### Three shapes of request

Every media request follows the shape the [system map](./overview.md)
describes for chat: the API node that takes it sends a command to the master,
the master records a task on one running instance, the worker on that node
hands it to its runner, and output comes straight back to the API node on the
data plane. What differs is how long the caller waits and how the bytes move.

| Shape | Used by | The caller... |
|---|---|---|
| **Held request** | Images (`/v1/images/*`), text to speech, transcription, translation | Waits on one HTTP request, optionally streaming (SSE, NDJSON or raw audio) |
| **Job** | Video (`/v1/videos`) | Gets a job object at once, polls it, then downloads the result |
| **Socket** | Realtime transcription and voice (`WS /v1/realtime`, `WS /v1/fabric/chains/speech`) | Holds one WebSocket for a whole spoken session |

No media request places a model. Like chat, it is refused when no running
instance of the model can serve it.

### Media bytes travel on their own planes

The event log carries only what nodes must agree on. Media bytes ride
node-addressed topics on the data plane (see [Networking](./networking.md)),
each with its own bounds, so a large upload cannot delay control traffic or
another caller's output. The common pattern is: the API holds the bytes until
the master's `TaskCreated` names the instance, then sends them directly to the
node (or nodes) that will run the task, which verify order, size and SHA-256
digest before the runner may start.

| Topic | Direction | Carries | Notable bounds |
|---|---|---|---|
| `VISION_MEDIA` | API to worker | Image edit inputs; video reference attachments (`payload="reference_media"`, raw bytes keyed by slot) | Images: 24 MiB raw per request. Video: up to 16 attachments, 512 frames and 256 MiB per request; 1 GiB pending across the node. Five-minute acknowledgement deadline |
| `OUTPUT_MEDIA` | Worker to API | Finished video container and thumbnail (also music and separation results) | 4 GiB per artifact; worker keeps its copy until acknowledged or five minutes pass |
| `SPEECH_MEDIA` | API to worker | TTS reference audio; batch STT audio | 25 MiB per upload; 512 MiB pending at the API, five-minute expiry |
| `REALTIME_AUDIO` | API to worker | Live PCM16 frames for realtime transcription | 1 MiB per frame; Zenoh only for a remote worker |
| `DATA` | Runner to API | Progress frames, image chunks, audio chunks, transcripts, the video manifest | Ordinary output lifecycle (see [Text inference](./text-inference.md)) |
| `PROVIDER_DATA` | Both | Speech capability provider frames (`tts`, `stt`, `stt.realtime`, `vad`) | 1 MiB inline media per frame |

`VISION_MEDIA` goes to every rank of an MLX instance (distributed vision needs
identical input on each), but only to the driver of a llama.cpp RPC instance,
because RPC donors never run inference. Each target returns `accepted`; a
missing acknowledgement fails the request. `OUTPUT_MEDIA` mirrors that in the
other direction: an `opened` frame, ordered raw chunks, a `completed` frame
with the digest, and an `accepted` or `transport_failed` answer from the API.
Packet formats are in `routing/vision_media.py`, `routing/output_media.py`,
`routing/speech_media.py` and `routing/realtime_audio.py`.

### Images

Image models come in two kinds, chosen by the card:

- **MLX image cards** (no `image` section) run on the `mlx` engine through
  mflux, on Apple Silicon, and can split across nodes.
- **Native image profiles** carry an `image` section and run on the
  `stable_diffusion_cpp` engine, on exactly one GPU of one node, never on CPU.

`POST /v1/images/generations` validates the request against the card, sends an
`ImageGeneration` command, and either collects the result or streams it as SSE.
A native profile streams finals even with zero previews; an MLX card streams
only when the caller asks for partial images. The runner emits base64
`ImageChunk` frames on `DATA`; the API reassembles them and answers with
`b64_json`, or stores the image in its `ImageStore` and answers with a URL
served by `GET /images/{image_id}`. Stored images live one hour, on the API
node that made them, and are not kept across an API restart.

`POST /v1/images/edits` takes one `image` field or an ordered `image[]` array,
up to 24 MiB in total (413 above that), and sends the bytes over
`VISION_MEDIA` once the instance is chosen. Ordered references use slot-indexed
frames and become worker-local files; input bytes are never replicated. A
streaming client that disconnects cancels the command; the dashboard owns its
SSE response for native profiles, so Stop closes the stream and cancels the
underlying command.

`POST /v1/instances/{instance_id}/images/generations` runs on one exact
instance, for qualification and controllers. The caller supplies
`allowed_node_install_ids`; every rank of the instance must belong to that
persistent installation allowlist, or the API answers 409 before dispatch.
The command carries `ImageGeneration.target_instance_id`, and the master fails
an unavailable target rather than choosing another replica. The response names
the instance in `X-Skulk-Instance-Id`, for JSON and SSE alike.

**What a native image card declares.** The `image` section
(`shared/models/image.py::ImageCardConfig`) names the family
(`qwen_image_21`, `qwen_image_21_turbo`, `flux_2_klein_4b`, `flux_3_klein`,
`flux_3_klein_base`, `moss_image`, `z_image_turbo`, `sdxl`), every component
file with its digest (diffusion model, text encoders, VAE, tokenizer), the
default canvas, the dimension multiple, the pixel ceiling, how many ordered
reference images edits accept (up to ten), and the sampling defaults. A card
declares `ImageToImage` exactly when it accepts references. Some families worth
knowing:

- **FLUX.3 Klein and Klein Base** have separate profiles with their own
  sampling defaults; edits accept up to ten references.
- **MOSS Base and SFT** (`moss_image`, Qwen3.5-9B text encoder, external
  tokenizer, FLUX.2 VAE) generate only, with 50-step Euler at CFG 3 and a
  16-pixel grid.
- **SDXL** adds `image.unet_structure` for its uneven module widths; the
  card's layer count is the module count and its hidden size the widest
  module. It says nothing about splitting or KV cache, and `/v1/models`
  exposes it as `image.unetStructure`.

The API forwards prompts literally, including JSON layout descriptions and
textual bounding boxes, and never runs a hidden prompt upsampler; a caller who
wants a rich caption can write one with any language model. Components may
declare a `tensor_format` and `parameter_count`; packed formats are expanded
into a derived cache before load and admission budgets the effective
precision, as [Built-in engines](./engines.md#native-image-engine-stable_diffusion_cpp)
describes along with the per-family load flags. A download selects every
pinned file the card names, as [Model store](./model-store.md) describes.

### Video

Video generation renders a clip with a synchronized audio track from a prompt,
key frames or reference media. It runs on one of three engines: `comfy` on
Linux NVIDIA and AMD Strix Halo, `mlx_video` on Apple Silicon, and
`test_video` for tests (see [Built-in engines](./engines.md)). Every video
engine is single-host.

#### What the card declares

A video model is an ordinary card with a `[video]` section
(`VideoCardConfig` in `shared/models/model_cards.py`). It states model truth
and names no engine:

- **Modes.** `t2va` (text only), `fl2va` (text plus a first frame, a last
  frame, or timed key frames) and `ref2va` (numbered reference images, clips
  and audio). Each mode implies one task (`TextToVideo`, `ImageToVideo`,
  `ReferenceToVideo`), and the card's `tasks` list must match exactly, so the
  catalog, placement and dispatch read the same story.
- **Time and grid.** `min_seconds`, `max_seconds`, `fps`, and the trained
  frame grid: a frame count is valid when
  `count % frame_grid_multiple == frame_grid_offset`, and Skulk snaps a
  request up to the next valid count.
- **Canvas.** `canvas_multiple`, `default_short_edge`, `max_pixels`, and
  advertised `aspect_ratios`.
- **Audio.** Whether output carries audio, at what rate and channel count.
- **Sampling defaults.** Steps and the trained video and audio sigma shifts.
- **Reference limits.** Images, clips, audio, total files and clip durations;
  required when `ref2va` is declared.
- **Companions.** Pinned extra files, each with a kind: `lora` (with its
  trained step count and shifts), `model_patch` (a ControlNet union),
  `embedding` (prompt styles), `graph_template`, `preprocessor` (guide weights
  with a role: pose estimator, person detector, depth estimator, and their own
  `license`), `latent_upscaler`, `duration_head` and `video_decoder`. An
  external companion repository must carry its own immutable revision, and
  every file from one repository must pin the same revision.
- **Family facts** for LTX-2.5: the transformer variant (`distilled` or
  `dev`), and whether the selected files support generated key frames, source
  audio, editing (`retake`, `extend`) and timed scene prompts.

A card may also carry a `[license]` section with operator-facing facts,
including a `display_name` that user interfaces must show prominently when the
license requires attribution. Skulk shows it and never enforces it.

Video cards are listed by default, as image cards are, because a packaged app
has no launch environment to opt in through; `SKULK_ENABLE_VIDEO_MODELS=false`
hides them on a node and stops it offering the engine. A cluster with no
machine that can run the video engine is told so in plain words when it places
one (`describe_backend_hardware` in `shared/backends.py`). The registry's
MiniMax H3 cards pin every file of the ComfyUI repack by size and content
identity. The test engine's card ships beside the engine
(`worker/runner/test_video/`) because it names no artifact and the registry
can never supply it.

For an LTX exact bundle, local upscaler, duration head and alternative decoder
paths, sizes and revisions must agree with the primary manifest and revision;
externally pinned packs stay separate downloads. A card declaring source audio
or editing cannot set `max_files` to zero. None of these checks depend on
hardware qualification.

#### A video job

```mermaid
sequenceDiagram
  participant C as Client
  participant A as API node
  participant M as Master
  participant W as Worker and runner
  C->>A: POST /v1/videos
  A->>A: validate against card, hold attachments, record job
  A->>M: VideoGeneration
  M->>W: TaskCreated on one instance
  A->>W: VISION_MEDIA reference attachments
  W->>A: DATA progress frames, then manifest
  W->>A: OUTPUT_MEDIA container and thumbnail
  A->>A: verify against manifest, complete job
  C->>A: GET /v1/videos/{id}, then /content
```

1. **The API validates and admits.** `POST /v1/videos` takes JSON for text
   only, or multipart whose file parts are the attachments (`first_frame`,
   `last_frame`, timed `keyframe` parts paired with `keyframe_at` seconds,
   repeated `reference`, and the workflow attachments below). Multipart must
   declare a `Content-Length` (411 otherwise) and fit the per-request and
   node-wide media budgets before anything is spooled. The API resolves the
   mode from the attachments (an explicit `mode` must agree), and checks the
   request against the card: mode, duration range, canvas multiple and pixel
   ceiling, reference limits, style embeddings, and, for a control clip or
   mask, that the card carries a ControlNet for the mode and the preprocessor
   weights for the requested guide. Family rules run here too
   (`VideoGenerationTaskParams.validate_family` in `shared/types/video.py`):
   LTX controls on a non-LTX card, and H3 controls on an LTX card, are refused
   before dispatch. A node holds at most 32 live video jobs (503 above that).
2. **The job is recorded and the command sent.** The API stores a `VideoJob`
   (its ID is the command ID), opens the command's stream queue, holds the
   attachment frames, and sends `VideoGeneration`.
3. **The master picks an instance** (`video_generation_instances` in
   `master/main.py`): a single-host instance whose card declares the mode,
   whose ranks are not failed or stopping, and whose stamped engine build
   implements the requested controls (`video_request_supported` in
   `shared/models/video_support.py`). Ready instances come first, then the
   least busy. With no candidate the task is created already failed
   (`video_mode_unavailable`), so the caller's job ends at once.
4. **Reference media goes to the worker.** After `TaskCreated`, the API sends
   the attachments on `VISION_MEDIA`. The worker verifies each slot's digest,
   writes task-local files under `SKULK_VIDEO_INPUT_DIR/<command>/`, and only
   then lets the task reach its runner. Callers never supply a file path.
5. **The runner renders.** Each engine resolves the same render plan from the
   request and card (`worker/runner/video_plan.py`): the canvas from the trained
   short edge and aspect ratio, stepped down to the pixel ceiling; the frame
   count on the trained grid; steps from the request, the named adapter, or the
   card default; a reproducible seed. Progress frames on `DATA` move the job to
   `in_progress` with a coarse stage (`encoding`, `sampling`, `decoding`,
   `muxing`, `uploading`). The runner checks the finished container's real
   streams and dimensions (`worker/runner/video_probe.py`) before writing the
   manifest.
6. **The result travels in two halves.** The terminal `VideoChunk` on `DATA`
   carries the `VideoOutputManifest` (digest, size, content type, audio rate,
   thumbnail digest) and the resolved settings in `stats.engine`, so a take
   records what produced it. The worker rehashes the file against the manifest
   and streams it, plus a first-frame JPEG thumbnail, on `OUTPUT_MEDIA`. The
   API assembles each artifact in its `VideoStore`, verifying size and digest.
7. **The job completes only when both halves agree** (`_settle_video_job`):
   the stored container must match the manifest, a declared thumbnail must be
   present and match, and a request that asked for audio must have an audio
   track. A mismatch fails the job. The second half has ten minutes to arrive
   after the first.

`GET /v1/videos` pages through the node's jobs, `GET /v1/videos/{id}` returns
one, and `GET /v1/videos/{id}/content` returns the MP4 or, with
`variant=thumbnail`, the JPEG (409 until complete, 404 once expired). Cancel
and delete stop whichever phase the job is in: a render still running is
cancelled through the master, and a container already crossing
`OUTPUT_MEDIA` is stopped at the producing worker. Every failure path, whichever
half fails first, goes through one cleanup (`_finish_video_job`) that deletes
partial files, drops held frames and deadlines, fails the job and closes its
queue. A job already terminal is never touched, so a late failure cannot delete
a completed job's content.

#### How each engine renders

The engine mechanics are on [Built-in engines](./engines.md). What a video job
relies on:

- **ComfyUI, MiniMax H3 family.** The request is bound onto the node graph
  ComfyUI's own H3 workflow templates use (`worker/runner/comfy/graph.py`):
  `MiniMaxH3ImageToVideo` for text and key-frame modes or
  `MiniMaxH3ReferenceToVideo` for numbered image, clip and audio references,
  an optional turbo LoRA with its sigma shifts, the `res_multistep` sampler on
  a `simple` schedule, both decoders and the muxer. Those are defaults: a
  request may name the sampler (any the pinned ComfyUI offers except those
  that cannot serve distilled H3, listed with reasons in
  `VIDEO_UNAVAILABLE_SAMPLER_REASONS`), the schedule, either sigma shift,
  `ref2va` reference fidelity, the card's style embeddings (bound as
  `embedding:` tokens ahead of the prompt) and the codec (`h264` or `av1`).
  The card's ControlNet union steers a render when the request attaches a
  `control` clip, a `mask`, or a `source` clip behind that mask. These
  structural roles (`VIDEO_STRUCTURAL_ROLES`) never decide the mode, never
  count against reference limits and never reach the conditioning node; the
  patch loads through `ModelPatchLoader` and is applied with
  `MiniMaxH3FunControlNetApply` after the sigma shift, so its start and end
  fractions land on the schedule the sampler walks. The control clip is
  ordinary footage: the render derives the guide from it, pose (RT-DETR person
  detection, then SDPose whole-body keypoints drawn as skeletons), depth
  (Depth Anything 3) or Canny edges, using ComfyUI's own preprocessor chains
  and the card's preprocessor companions. A card derives a guide only when it
  carries the ControlNet for the mode and every weight that guide needs;
  `/v1/models` lists what each card derives.
- **ComfyUI, LTX-2.5 family** (`worker/runner/comfy/ltx*.py`). Distilled
  generation uses its Gemma 4 text encoder, joint audio and video latents, a
  fixed eight-step base stage at half resolution, a pinned `spatial_x2` latent
  upscaler and a three-interval refinement. Image anchors are applied again at
  full resolution, and appended guide tokens are cropped before upscaling and
  before the final decode. Both stages count toward progress and timing. A
  silent request still samples the joint audio branch and drops audio only
  when muxing, because muting the output is different from changing the
  model. Output edges must be multiples of 64 and at least 128 pixels (each
  stage's latent grid is 32 pixels and the first stage runs at half size). The
  card's declared transformer variant decides the pipeline: a dev or
  undeclared checkpoint cannot silently use distilled sampling.
- **MLX video** (`worker/runner/mlx_video/`). Runs LTX-2.5 distilled, dev and
  native HQ pipelines on their pinned schedules, in an isolated process per
  render that sees only the card's selected local files, with Hugging Face
  access forced offline. Missing Gemma 4, projection, VAE, tokenizer or
  quantization files fail before loading. It writes H.264 only and does not
  implement detailing, Union control, Motion Track or inpainting; the master
  never sends it those, and its planner refuses inpainting and detailing again. Its memory
  admission is described under Limits.

#### LTX-2.5 request controls

Beyond the prompt and canvas, an LTX-2.5 request can choose a pipeline and
decoder, guided negative conditioning with base-stage CFG, STG and
per-modality scales (dev only; distilled stages refuse guidance), the spacing
of generated key frames, and an automatic duration within bounds. Each control
needs three things to agree, and each is checked at a different point:

- **The card** must carry the files the control needs (checked by the API in
  `validate_family`).
- **The instance's engine build** must implement it. Skulk matches requests
  against the exact build stamped on the instance, never against newer
  inventory on the node and never against hardware qualification, so an older
  instance does not inherit features its build lacks. The master filters
  instances this way, and the runner refuses again before building a graph.
  Comfy features come from issued extension wheels; MLX video features from
  the native wheel. `/v1/models` exposes workflow defaults and the issued
  feature builds so clients can match an instance's stamp.
- **The worker** prepares and bounds the media the control brings.

| Control | Card needs | Engine build needs | What the worker and engine do |
|---|---|---|---|
| Dev two-stage | `dev` transformer, `distilled_refinement` LoRA | Any LTX build (Comfy base or MLX video) | Guided base stage, distilled refinement LoRA, base audio frozen during refinement |
| HQ (`pipeline=hq_two_stage`) | Refinement LoRA | `res2s` (Comfy extension), or any published MLX video wheel | Comfy: 15 base intervals with the LoRA at 0.25, per-modality guidance with rescaling (video 0.45, audio 1.0), then three joint refinement intervals at LoRA 0.5; output keeps the base-stage audio. Sampler and scheduler overrides are refused. Native HQ job records report their published profile separately: no base-stage LoRA, the selected refinement strength, the same rescaling |
| Detailing (`pipeline=dfr`) | Generated key frames, `dfr_spatial` LoRA; `temporal_x2` upscaler for temporal passes | Comfy only. Image-conditioned DFR uses stock nodes; text-only DFR needs the issued `dfr` feature | Generated key frames carry from base through spatial refinement. An optional temporal x2 pass doubles frame density and conditioning FPS together and freezes the existing audio. The extension's `SkulkLTXAddGeneratedKeyframes` bridge restores the sampling mask that upsampling drops, keeps existing masks, and, if anchors fill every default detailing slot, picks one interior frame in the largest free gap (a fully occupied canvas is refused). Fixed Euler sampling; fixed duration |
| Automatic duration | `duration_head` companion | Any LTX build | The predicted, bounded frame count feeds both video and audio allocation; timed key frames must precede the lower bound |
| Diffusion decoder | `diffusion_decoder` (`video_decoder` kind) | Any LTX build | Alternative decode; the base VAE stays for conditioning. Auxiliary files are never mistaken for primary components |
| Generated key frames | `generated_keyframes` | Any LTX build | Key-frame tokens are stripped before upscaling; standard HQ removes internal slots before upscaling, DFR carries them |
| Source audio (`audio_conditioning`) | `audio_conditioning`, one audio reference allowed | The `audio_conditioning` feature on MLX video; the base distilled two-stage path on Comfy | Exactly one audio reference plus optional image anchors. The normalized source audio is frozen in both stages and its waveform is the audible output. Comfy encodes it through a view of the audio VAE with ComfyUI's generic crop disabled, which would otherwise trim the waveform to 4096-sample boundaries; the cached VAE is unchanged |
| Retake and extend (`editing`) | `editing` lists the operation; a source video allowed | `retake` or `extend` feature (Comfy extension or MLX video wheel) | One `source_video` and an explicit size. Retake and dev extension use one full-resolution pass; distilled extension uses two passes and restores full-resolution source context before refinement. Each VAE keeps its own causal clock. Unchanged decoded source frames and normalized audio are restored before lossy encoding; cached inputs are never changed |
| Timed scene prompts (`prompt_relay`) | `prompt_relay` | `prompt_relay` feature (Comfy extension or MLX video wheel) | Fixed duration; each local scene must cover at least one latent frame. Comfy measures text columns with the placed Gemma 4 tokenizer, encodes global and local text once, and gates video text attention over time with a fixed soft Gaussian; start tokens, global text, connector registers and guide rows stay ungated, and audio uses the whole prompt. Each stage binds its own grid. Temporary bias is built in query chunks capped at 32 MiB, each honoring ComfyUI's interrupt, and the patched methods and job tensors are restored and cleared after success, failure or cancellation |
| Union control (`union_control`) | `union_control` LoRA, plus preprocessor companions for a derived guide | `union_control` feature | One aligned control video and an optional opening image, distilled two-stage only. The guide is either prepared by the caller or derived natively (Canny, SDPose with RT-DETR, Depth Anything 3). The worker fully decodes and bounds the control clip. Output edges must be multiples of 128, because the half-resolution stage carries a half-size reference. The extension's `SkulkLTXUnionGuide` checks the loaded adapter's metadata; guide tokens are cropped before upscaling and the original transformer refines. `/v1/models` lists these choices under `union_guides`, separate from H3 `guides` |
| Motion Track (`motion_tracks`) | `motion_tracks` LoRA | `motion_tracks` feature | See below |
| Inpainting (`inpainting`) | `inpaint` LoRA, distilled | `inpaint` feature | See below |

Union, Motion Track and inpainting capability is derived from the named LoRA
companion, never from a separate card flag. A candidate extension that has not
been issued grants none of these features and creates no install offer.

**Media preparation.** Source clips, masks and control videos are measured and
decoded by `worker/runner/video_input.py`, a bounded PyAV helper bundled in
the owned wheel and run by the selected engine's own interpreter, so no host
`ffprobe` is needed; `video_input_process.py` owns its deadline, cancellation
and descendant cleanup. The worker verifies the complete source and bounds
both the decoded source and the decoded output to 2 GiB of pixels. Native
timeline operations use these decoded facts rather than upstream probing.

**Motion Track** is a separate single-stage LTX workflow. The request carries
strength-only controls; the trajectories are a version-one JSON attachment
(`motion_track_data`, `application/json`, at most 16 paths, one normalized
position per path per output frame) sent on the same verified reference plane,
so only its metadata enters replicated state (`shared/types/video_motion.py`).
Both the API and the worker check that it covers the complete requested
timeline. It needs exactly one opening image. Canvas defaults are resolved
before dispatch, and the geometry rules are kept byte-identical in Core and the
wheel (`shared/types/motion_geometry.py`), with separate bounds for retained
guide pixels and for the transient raster, overlap and resize workspace. The
wheel draws the pinned trail format one high-resolution frame at a time,
checking for cancellation between frames. The full-resolution base applies the
opening image and a half-grid guide, crops the guide tokens before ordinary
tiled decoding, and has no spatial refiner; its offers publish their own frame
mode and eight-step defaults and do not require the spatial upscaler.

**Inpainting** regenerates the white region of a mask over a source video. It
is distinct from temporal editing: the request carries `VideoInpainting`
placement (non-negative offsets on an explicit output canvas of at most 4096
pixels per edge), and the source's real dimensions come from the worker's
decode, never from the caller. The MLX video runner refuses inpainting before
reading weights, and Comfy repeats the issued-build check before building a
graph. Preflight runs the media helper to measure source and mask geometry and
check their frame clocks match. A still mask applies to every frame; a video
mask must be a complete, silent timeline. Before ComfyUI builds image batches,
the worker checks the offsets and reserves at most 16 GiB for cached pixels,
audio, latents and the per-frame blending pyramid
(`worker/runner/comfy/inpaint_input.py`), separate from model and sampling
memory. The extension supplies strict placement, mask preparation, per-frame
Laplacian blending, adapter metadata checks and frozen source audio; the base
stage appends its guide, crops it before tiled decode and blends at half
resolution, then a two-interval Euler refinement shares the LoRA and frozen
audio without appending another guide. The stage-by-stage settings are in the
[reference](../architecture-reference.md#comfy-motion-track-media).

### Speech

Speech models are ordinary cards with an `[audio]` section, one node per
model. Two engines serve them: `mlx_audio` on Apple Silicon (see
[Built-in engines](./engines.md#mlx-and-mlx-audio)) and `audio_cpp_speech`,
a local audio.cpp server, on Linux AMD, NVIDIA and CPU nodes (see
[audio.cpp speech](./engines.md#audiocpp-speech-audio_cpp_speech)). A card's
files are for one of them, so the Apple build and the GGUF build of a model
are two cards. The platform table keeps speech cards off the text engines,
so a speech card lands only on a node that advertises its speech engine.
Every route below behaves the same on both. The card declares what the model truly supports:
`supports_streaming`, `supports_realtime`, `supports_reference_audio`,
`supports_translation`, fixed `voices` with an ordered `voice_catalog`
(display and preferred-language metadata) and a validated `default_voice`.
Every surface below gates on these declarations rather than on the model
family.

The speech runner (`worker/runner/speech/`) is two halves. `shell.py` holds
what does not depend on the engine: the task loop, status and cancellation,
tracing, error reporting, the order of realtime frames, and the shape of
every audio and transcript chunk. `runner.py` is the `mlx_audio` half: it
loads the model and calls it. A second speech engine subclasses the shell
and supplies its own load, synthesis, transcription and realtime session, so
what a caller sees on the wire is decided in one place for every engine.

**Text to speech.** `POST /v1/audio/speech` sends a `SpeechSynthesis` command;
the runner (`worker/runner/speech/`) emits `AudioChunk` frames on `DATA`. A
batch request returns one raw audio body. A card declaring streaming can also
stream, as independently encoded MP3 segments or headerless mono 16-bit PCM,
with the PCM framing described in response headers before the body begins. The
API applies the card's default voice only when the caller omits `voice`.
`GET /v1/audio/voices` lists the voices a mounted card declares. A voice may be
a model-native speaker or a **bundled reference profile**: the API sends only
its stable identifier, and the selected worker resolves a checksummed local
MP3 and its exact transcript (`shared/models/reference_voices.py`); the bytes
and path never enter commands, state or the event log.

**Reference audio.** A card declaring reference-audio support accepts a
bounded multipart upload on the same route. The API pins the command to one
ready instance and sends the file over `SPEECH_MEDIA`; only metadata rides the
command. This needs the node-addressed Zenoh data plane (503 otherwise),
because private audio is never broadcast. The worker verifies ordered chunks
and a terminal digest in bounded memory, and the runner writes a
request-scoped temporary file for the upstream library and deletes it in a
`finally` block. Cancellation, transport failure, malformed input and expiry
all clear pending media. An upload overrides the voice catalog, so `voice` and
`reference_audio` together are refused.

**Speech to text.** `POST /v1/audio/transcriptions` accepts an upload of up to
25 MiB, holds it until the master's `TaskCreated` names the instance, then
sends raw `SPEECH_MEDIA` frames to that worker, which checks the task owner,
frame count and SHA-256 before the runner starts. Transcripts return as
`TranscriptionChunk` frames. A batch request returns the requested format; a
card declaring streaming can return the model's own deltas as typed SSE or
progressive NDJSON, and a client disconnect cancels the command.
`POST /v1/audio/translations` (to English) is served only by a card declaring
`supports_translation`.

**Speech as capabilities.** The same command paths back first-party capability
providers on `PROVIDER_DATA` (see [Extensions](./extensions.md)):

| Capability | What it does | Advertised when |
|---|---|---|
| `tts@1.0.0` | A provider call becomes `SpeechSynthesis`; raw MP3 frames return | An eligible TTS model and its routable runners are ready; admission rechecks the model, and cancelling the call cancels the command |
| `stt@1.0.0` | Callers send bounded encoded audio, half-close input, and get one final transcript | Ready mounted STT capacity |
| `stt.realtime@1.0.0` | Bidirectional: mono PCM16 in, partial and final transcripts out | A card declaring both streaming and realtime has ready, reachable capacity |
| `vad@1.0.0` | Bidirectional voice-activity detection | Always, on every production API node; needs no model |

**Realtime transcription.** Admission pins a `RealtimeAudioTranscription` task
to one ready single-host instance, preferring a local one. The caller's PCM
then goes from the API node to that worker on `REALTIME_AUDIO`, through a
same-node short circuit when local or node-addressed Zenoh when remote. Remote
capacity is not offered at all without Zenoh, because private audio is never
broadcast on the gossipsub fallback. PCM is never event-sourced; transcripts
return on `DATA`.

**Voice activity detection.** `vad@1.0.0` (`extensions/vad.py`) accepts mono
PCM16 at 8, 16, 32 or 48 kHz, re-frames any chunk size into exact WebRTC
classifier windows, and emits `speech_started` and `speech_stopped`
boundaries governed by bounded minimum speech, silence hangover, preroll and
maximum utterance length. Media is processed per call and never kept.

**The realtime WebSocket.** `WS /v1/realtime` (`api/realtime.py`) lets standard
OpenAI-dialect realtime clients hold a spoken conversation without knowing
about providers. Same-origin browsers and origin-less SDK clients send bounded
base64 24 kHz mono PCM16 append and commit events; the edge decodes them into
provider frames and returns transcript delta and final events. One socket
carries a whole session: each committed utterance is a separate provider call
with linked item IDs, VAD state resets each turn, and a new turn is refused
while the last one drains, so provider calls never overlap.

- **Server VAD** moves turn-taking to the server: the edge resamples appended
  audio into classifier frames, emits speech start and stop, forwards audio
  only up to the boundary, and commits on silence or at the maximum length.
- **A response configuration** makes the socket a full voice loop: each final
  transcript goes to a mounted chat model with an output ceiling of 1 to 4096
  tokens (256 by default) and hidden reasoning off by default, then optionally
  to a mounted `tts@1.0.0` provider, producing assistant text and MP3 audio
  events. Explicit cancellation and barge-in (the caller speaking over the
  answer) cancel the chat and TTS work; closing the socket cancels the
  provider.

`WS /v1/fabric/chains/speech` exposes the same bridge as an explicit
composition: its typed session update names the STT model and optional chat,
TTS and voice participants, and inherits the same admission, routing,
bounded conversation text, cancellation and barge-in rules. The normative wire
contracts for both sockets are in
[Speech Providers and Realtime Transcription](../speech-fabric-realtime.md).

### The dashboard voice loop

The dashboard composes these surfaces in chat (`dashboard-react/src/audio/`):

- **Speaking.** A mounted TTS model can speak draft text, replay an assistant
  message, or auto-speak final answers. The dashboard requests PCM, splits the
  visible answer into ordered sentences, starts the next synthesis as soon as
  the previous response is read, and appends every response to one bounded
  playback timeline. Playback starts with the first PCM rather than waiting
  for lookahead, so an underrun is a natural pause. HTTPS and localhost use an
  `AudioWorklet`; plain LAN HTTP schedules 100 ms `AudioBufferSourceNode`
  frames. Stop aborts queued and active synthesis. The voice picker can choose
  the first voice matching the preferred language and keeps it for every
  sentence of one response.
- **Reference clips.** Shown only for a TTS card declaring reference audio.
  The clip stays in the browser until synthesis, the same file is reused for
  every sentence of one response, and choosing another TTS model clears it.
  Persistent custom voices are a separate resource.
- **Listening.** A mounted STT model transcribes a browser recording into the
  draft box. A realtime card gets the live microphone path only when the card
  declares it and the local API node advertises `stt.realtime`; an
  `AudioWorklet` then captures and resamples the microphone to the edge's
  24 kHz PCM16. Batch-only cards keep `MediaRecorder` upload. Microphone
  controls need a secure context (HTTPS or localhost).

## Where the code is

Paths are under `src/skulk/` unless they say otherwise.

| Module | What it does |
|---|---|
| `api/main.py` | Media routes, validation, command dispatch, vision and speech media staging, output assembly, video job settlement |
| `api/video_jobs.py` | `VideoJob` records and the bounded registry mirrored to `jobs.json` |
| `api/video_store.py` | `VideoStore`: assembling, verifying, expiring and evicting finished artifacts (also used for music) |
| `master/image_store.py` | `ImageStore`: one-hour image results served by `/images/{id}` |
| `api/realtime.py` | `WS /v1/realtime` and the speech chain bridge, server VAD, response loop |
| `extensions/speech.py`, `extensions/vad.py` | `tts`, `stt`, `stt.realtime` and `vad` capability providers |
| `routing/vision_media.py`, `output_media.py`, `speech_media.py`, `realtime_audio.py` | Media packet types and binary framing |
| `shared/types/video.py` | Video request parameters, reference roles, family validation, manifest, stats |
| `shared/types/video_motion.py`, `video_inpainting.py`, `motion_geometry.py` | Motion Track data, inpainting placement, shared motion geometry |
| `shared/models/model_cards.py` | `[video]`, `[audio]` and `[license]` sections |
| `shared/models/image.py` | Native image profiles (`[image]`) |
| `shared/models/reference_voices.py` | Bundled reference voice profiles |
| `shared/models/video_support.py` | Matches a request's controls to an instance's exact engine build |
| `shared/models/video_memory.py` | Staged weight accounting for MLX video |
| `master/main.py` | `video_generation_instances` and image, video and speech task creation |
| `worker/main.py` | Reference media verification, speech media assembly, video output streaming |
| `worker/runner/video_plan.py`, `video_probe.py` | Shared render plan; container fact checks |
| `worker/runner/video_input.py`, `video_input_process.py` | Bounded source media measurement and decoding, and its supervision |
| `worker/runner/comfy/` | H3 graph (`graph.py`), LTX graphs (`ltx*.py`), inpainting preflight |
| `worker/runner/mlx_video/` | Native video plan, memory admission, process |
| `worker/runner/stable_diffusion_cpp/`, `image_models/` | Native and MLX image runners |
| `worker/runner/speech/` | Speech runner: the engine-neutral shell (`shell.py`) and the mlx-audio half (`runner.py`) |
| `packaging/skulk-comfy-ltx/` (repository root) | Source of the issued Comfy extension nodes |
| `dashboard-react/src/audio/` (repository root) | Dashboard speech playback, realtime capture and voice selection |

## What it stores

| What | Where | Owner |
|---|---|---|
| Video job records | `SKULK_VIDEO_STORE_DIR/jobs.json` (256 retained, 32 live) | API node that took the job |
| Finished videos and thumbnails | `SKULK_VIDEO_STORE_DIR/<command>/`, 24 hours, 32 GiB by default | API node's `VideoStore` |
| Image results | `SKULK_IMAGE_CACHE_DIR`, one hour, index in memory only | API node's `ImageStore` |
| Verified video reference files | `SKULK_VIDEO_INPUT_DIR/<command>/<slot>.<ext>` | Worker, removed with the task |
| Rendered containers awaiting delivery | `SKULK_VIDEO_OUTPUT_DIR/<command>/` | Worker, until acknowledged or five minutes pass |
| Pending speech media | Process memory, bounded and expiring | API, then worker |
| TTS reference audio for one request | Temporary file | Speech runner, deleted after generation |
| Held media awaiting placement | Process memory, per-command and node-wide bounds | API |

None of these enter `State`. The only replicated record of a media request is
its task (with attachment metadata: role, kind, size, digest) and its terminal
outcome.

On restart, the API re-reads `jobs.json`: completed jobs whose artifacts
survive are re-attached (and hashed again on first access), jobs whose
artifacts do not are marked failed, anything still in flight is marked failed,
and directories no job can serve are deleted.

## How it connects

- **Commands:** `ImageGeneration`, `ImageEdits`, `VideoGeneration`,
  `SpeechSynthesis`, `AudioTranscription`, and the realtime task created by
  the provider. See [State and events](./state-and-events.md).
- **Topics:** `VISION_MEDIA`, `OUTPUT_MEDIA`, `SPEECH_MEDIA`,
  `REALTIME_AUDIO`, `DATA` and `PROVIDER_DATA`. See
  [Networking](./networking.md) and the
  [reference](../architecture-reference.md#pubsub-topics).
- **Endpoints:** `/v1/images/generations`, `/v1/images/edits`,
  `/v1/instances/{instance_id}/images/generations`, `/images`, `/v1/videos`
  (create, list, retrieve, `content`, `cancel`, delete), `/v1/audio/speech`,
  `/v1/audio/transcriptions`, `/v1/audio/translations`, `/v1/audio/voices`,
  `WS /v1/realtime`, `WS /v1/fabric/chains/speech`, and the media sections of
  `/v1/models`. See the [API guide](../api-guide.md).
- **Other parts:** [Model catalog](./model-catalog.md) owns the card
  sections; [Placement and memory](./placement-and-memory.md) places media
  models and charges their memory; [Built-in engines](./engines.md) installs,
  launches and stamps the media engines;
  [Workers and runners](./workers-and-runners.md) runs the dispatch loop the
  Comfy and image runners use; [Model store](./model-store.md) downloads
  components and companions; [Extensions](./extensions.md) hosts the speech
  capabilities; [Music and separation](./music-and-separation.md) shares the
  `OUTPUT_MEDIA` plane and `VideoStore` class; [Dashboard](./dashboard.md)
  draws the media surfaces.

## Rules it keeps

- **Media bytes never enter the event log or `State`.** Only metadata (role,
  size, digest) is replicated; the bytes go node to node on bounded data-plane
  topics, because a single clip would otherwise be copied to every node.
- **Bytes wait for placement, then go only where the task runs.** Holding them
  until `TaskCreated` means nothing is uploaded to a node that will not run
  the task.
- **Everything received is verified before use.** Workers check order, size
  and digest before a runner sees input; the API checks the output against the
  runner's manifest before a job completes. A mismatch fails the request
  rather than serving bytes nobody described.
- **A video job completes only when the manifest and the container agree.**
  The two travel on different planes and may arrive in either order.
- **Private audio is never broadcast.** Reference audio and remote realtime
  audio need node-addressed Zenoh; without it the feature is refused or not
  offered.
- **The card states model truth; the instance's build states what can run.**
  A control needs both, and matching uses the exact build stamped on the
  instance, so an old instance never borrows a newer build's features and
  missing hardware tests never exclude a compatible GPU.
- **Unsupported controls are refused before dispatch,** first by the API
  against the card, then by the master against the build, then by the runner
  before it builds a graph or reads weights.
- **One cleanup owns every video failure.** Whatever fails first, the same
  function deletes partial files and releases buffers, and a terminal job is
  never touched again.
- **Native media processes are reaped as whole groups.** Media preparation and
  native rendering share `utils/process_groups.py`: the supervisor observes
  the leader's exit without reaping it, stops every remaining descendant, then
  releases the process ID, so a group is never signalled after its ID could be
  reused. On macOS a permission refusal is ignored only when no live member
  remains; real cleanup failures propagate, and private protocol files are
  removed even when cleanup fails.
- **Prompts are forwarded as written.** No hidden rewriting or upsampling.

## Limits

- **Every media engine is single-host**, except MLX images. Video engines
  never shard; native images need exactly one GPU and no CPU lane.
- **Jobs and results are local to one API node.** Video jobs, their content
  and image URLs live on the node that took the request; another node's API
  cannot list or serve them.
- **Video content expires after 24 hours,** and the store evicts the oldest
  completed jobs when a new artifact would exceed its ceiling
  (`SKULK_VIDEO_STORE_MAX_BYTES`, 32 GiB by default) or leave less than 1 GiB
  free. Eviction never takes a job still receiving an artifact or one whose
  other half is still in flight; if nothing can make room, the new artifact is
  refused. Image results expire after one hour and do not survive a restart.
- **MLX video memory is estimated, not enforced by Metal.** Admission
  (`shared/models/video_memory.py`) charges the larger of the selected text
  encoder and connector group or the rest of the pack (the engine releases the
  first before loading the second), plus common overhead and the worker's live
  check; unknown layouts keep full-artifact accounting. Before rendering,
  `worker/runner/mlx_video/memory.py` reads bounded tensor headers and checks
  the request's geometry, joint sampling, source buffers and decoder workspace
  against that reservation. A card's `runtime.video_memory_budget_bytes` can
  raise the reservation for larger workloads but never lower it; Comfy
  placements honor the same budget, because a Comfy render's working set
  exceeds its weights (an LTX int8 render at 20 seconds and 1080p measured
  about 60 GiB beside 48 GiB of weights and overhead). The process
  gets only its checked decode budget, with inherited upstream tuning
  stripped, refuses a decode whose smallest tile cannot fit, and is reaped on
  live memory pressure or excess RSS. Streaming the transformer and staged
  decode do not pool memory across Macs or prove that a model fits one.
- **Reported video memory is the accelerator peak.** The native engine marks
  decoding at its real decode-and-save call and disables a profiler reset that
  would erase earlier peaks, so the reported Metal peak covers the whole
  render. It is not host RSS, and the two must not be added.
- **Native video keeps the first wheel's contract.** Baseline jobs sent to
  the native engine carry none of the newer advanced fields, so the first
  published wheel stays usable; advanced support is bound to the features a
  published wheel declares.
- **Video request limits:** 16 attachments, eight timed key frames and an
  8,000-character prompt per request, 32 live jobs per API node.
- **Speech runs only on Apple Silicon** through `mlx_audio`, and realtime
  transcription to a remote worker needs Zenoh.
- **No media request places a model.** Place the model first; the dashboard
  and `POST /place_instance` do that.
- **Knobs worth knowing:** `SKULK_ENABLE_IMAGE_MODELS`,
  `SKULK_ENABLE_VIDEO_MODELS`, `SKULK_VIDEO_STORE_MAX_BYTES` and
  `SKULK_TEST_VIDEO_ENGINE`. The full list is in the
  [reference](../architecture-reference.md#configuration-knobs).
