---
id: inference
title: Inference and Media
description: Choose engines and serve text, vision, embeddings, images, speech, video and music.
---

Skulk connects model discovery, verified artifacts, placement and inference across
a cluster. A model's capabilities determine which requests it accepts; its engine
and the live nodes determine where it can run. A machine with a GPU is not
automatically compatible with every model or workload.

## Choose the workload

| Workload | Serving surface | Prerequisites |
| --- | --- | --- |
| Text and tool-calling chat | `/v1/chat/completions`, Responses, Ollama and Claude-compatible adapters | A placed text model; tool and reasoning behavior follows its capability profile. |
| Image understanding | Image content in chat messages | A vision-capable card and a compatible runner, including any pinned vision companion. |
| Embeddings | `/v1/embeddings` | A placed embedding model. |
| Image generation and editing | `/v1/images/generations`, `/v1/images/edits` | Image models enabled and a placed model for the requested task. |
| Speech synthesis | `/v1/audio/speech` | A placed TTS card; streaming and reference voices depend on card support. |
| Speech recognition and translation | `/v1/audio/transcriptions`, `/v1/audio/translations` | A placed STT card; translation requires declared translation support. |
| Realtime speech | `/v1/realtime` WebSocket and Fabric speech chain | Ready realtime STT capacity; optional VAD, chat and TTS compose the voice loop. |
| Video with optional synchronized audio | `/v1/videos` jobs | Video models enabled, a compatible video card and ComfyUI capacity. |
| Text-to-music | `/v1/music` jobs | A mounted `TextToMusic` card, a ready compatible audio.cpp engine and sufficient live resources. Qualification coverage does not restrict otherwise compatible hardware. |

See the [API guide](api-guide.md) for request schemas, streaming events, limits and
examples. Compatibility adapters expose supported subsets of their upstream APIs;
an OpenAI-compatible base URL does not imply that every OpenAI feature exists.

## From a card to a ready instance

1. Find a model in the catalog or add a custom model. Signed registry cards bind
   artifact identity and behavior; custom cards are operator-managed.
2. Inspect its capabilities and placement previews. Verify the proposed nodes,
   engine, memory and context capacity. `/models/requirements` is an advisory
   sizing read, not a reservation.
3. Launch the placement through the dashboard or instance API. The store or
   download path verifies the selected artifacts and stages local files.
4. Wait for the assigned runner to become ready, then send an ordinary request.

Ordinary inference does not place an unknown or unmounted model automatically.
A cached download is not a loaded runner, and a ready runner is not evidence that
an arbitrary workload fits its memory budget. Context limits, output length,
concurrency and media size all affect resource use.

Model compatibility combines card declarations, signed support evidence for exact
engine builds and artifacts, live node engine/hardware observations, and Skulk's
runner limitations. A model family name alone cannot establish support. See
[Model capabilities](model-capabilities.md), [Model cards](model-cards.md) and
[Model store](model-store.md).

## Engine and hardware choices

| Engine | Role |
| --- | --- |
| `mlx` | Apple Silicon text and vision, with dedicated MLX embedding and image runners; supported models can use pipeline or tensor sharding. |
| `llama_cpp` | In-process GGUF text on a single node with a compatible CPU/GPU backend. |
| `llama_server` | Managed external llama-server for GGUF text, including supported native speculative decoding and driver/donor RPC placements. |
| `vllm` | External GPU text serving with continuous batching and paged attention on supported CUDA/ROCm nodes. |
| `mlx_audio` | Single-node MLX Audio TTS and STT on Apple Silicon. |
| `audio_cpp_speech` | Separately installed, single-node audio.cpp server for TTS and STT on Linux and Windows AMD, NVIDIA and CPU nodes. |
| `comfy` | Managed headless ComfyUI for card-defined video and audio-video generation. |
| `audio_cpp` | Separately installed, single-node audio.cpp server for card-defined music generation. |

Multi-node support is engine- and model-specific. MLX sharding does not combine
Apple and Linux GPU memory into one universal execution pool. GGUF RPC placements
use a driver and compatible donors, while ordinary in-process llama.cpp remains
single-node. Consult [architecture](architecture.md), [vLLM](vllm-engine.md),
[NVIDIA nodes](nvidia-cuda-nodes.md) and [AMD Strix Halo nodes](amd-strix-halo-nodes.md)
for the relevant serving path. Speculative decoding requires the carded companion
and engine support; see [Speculative decoding](speculative-decoding.md).

## Vision and image workflows

For image understanding, send image content with a chat request to a vision-capable
model. Skulk transfers bounded input media directly to the ranks selected for the
task, verifies it, and waits for their acknowledgements before generation. Input
bytes do not enter replicated cluster state or the event log.

Image synthesis and editing use a separate model task and dedicated endpoints.
Image models appear in the catalog by default and run on Apple Silicon Macs; an
operator can hide them on a node with `SKULK_ENABLE_IMAGE_MODELS=false`.
Generation takes JSON; editing takes multipart image upload. Responses can contain
inline base64 bytes or a URL to content stored on the accepting API node. Optional
SSE partial images expose progress. Use the same origin for stored-image reads,
and save outputs you need to retain.

## Video jobs

Video models appear in the catalog by default and render on Linux nodes with an
NVIDIA GPU or an AMD Strix Halo GPU; an operator can hide them on a node with
`SKULK_ENABLE_VIDEO_MODELS=false`. Such a node installs the video engine (a pinned
ComfyUI runtime, about 7 GB) the first time a video model is placed on it, while
the model downloads, so that first placement takes longer; the placement preview
and the dashboard say so before you place it. `skulk doctor --fix` installs the
engine ahead of time, and operator-managed installations can provide
`SKULK_COMFY_BIN` and `SKULK_COMFY_ROOT` instead.
The model card defines supported modes: text-to-video (`t2va`), first/last-frame
conditioning (`fl2va`), or reference images, clips and audio (`ref2va`). It also
defines durations, frame grids, canvas limits, output audio and available adapters.
Select only modes and references supported by that card. A card may also pin guide
preprocessor weights hosted in other repositories (a pose estimator and the person
detector it crops with, a depth estimator); Skulk downloads them with the card at
their pinned revisions, and each names the license its repository declares.

Submit `/v1/videos`, retain the returned job ID, and poll its status. Download the
completed MP4 or thumbnail from that API node. Completion requires both the
terminal manifest and verified output bytes; progress alone is not success. Cancel
or delete through the job API when work is no longer needed. Output retention is
bounded: completed content expires after 24 hours and storage pressure may evict
older completed jobs sooner. Download durable results promptly.

Jobs and output storage belong to the accepting API node. After its restart,
retained completed artifacts are verified before serving and interrupted jobs are
marked failed. Do not treat a different API node as a transparent job replica.

`test_video` is a separate deterministic test engine enabled by
`SKULK_TEST_VIDEO_ENGINE`; its synthetic clips exercise the job and transport
lifecycle and are not model-generated video.

## Music jobs and engine preparation

Music capacity includes measured generation workspace beyond model weights:
ACE-Step reserves 10 GiB on CPU/CUDA/Vulkan; MiniMax reserves 2 GiB on
CUDA/Vulkan or 5 GiB on Metal. Placement and the worker load guard use the same
estimate. A supported hardware class still needs enough free memory for the
complete footprint, including Metal's system-RAM working-set ceiling.

Skulk ships without the audio.cpp engine package. When you mount a music card,
the API chooses a hardware-eligible node, asks that worker to fetch and verify
the pinned engine package, then waits for fresh node resources before ordinary
placement. Apple Silicon macOS, Linux `amd64`, and Linux `arm64` have CPU-capable
packages. Linux `amd64` has separate Vulkan and CUDA packages; its CUDA
package targets NVIDIA compute 8.9. Linux `arm64` has a CUDA package compiled
for NVIDIA GB10 compute 12.1. GPU selection uses declared engine compatibility,
actual package/compute requirements and observed runtime availability. Missing
representative qualification does not prohibit compatible hardware.
The pinned CPU/Metal package is `0.8.2.post2`; its MiniMax depth sampler starts
a fresh random stream for each audio frame. The Linux Vulkan and native CUDA
pins remain `0.8.2.post4` and `0.8.2.post1`, respectively. Registry support
matches the executable digest. Qualification for an older build retains its
original scope; real package compatibility determines the new package's eligibility.
The CUDA packages require CUDA 12 runtime, cuBLAS, and NCCL libraries in
the host loader path; its probe reports missing libraries before the lane can
be advertised. The package contains the server, model specs, and licenses;
model weights download separately. An offline node can use a verified cached package
but cannot fetch one. A failed preparation returns a mount error and leaves the
node serving its other workloads. `SKULK_AUDIO_CPP_BIN`,
`SKULK_AUDIO_CPP_VULKAN_BIN`, and `SKULK_AUDIO_CPP_CUDA_BIN` can point to
separate operator-installed builds, each of which must pass the same source
and device probes. Preparing a GPU wheel does not replace another music
instance's executable or build identity.
Managed CUDA preparation requires the package's actual compiled GPU class in
live node facts: `nvidia:sm-8.9` for Linux
`amd64`, or `nvidia:sm-12.1` for Linux `arm64`. These describe compute
architectures shared by matching GPUs, independent of node identity. A cached
package or a generic NVIDIA claim cannot widen a managed build's target.
The selected managed executable's identity is verified independently of qualification.
Managed packages require one observed NVIDIA device with a known matching
compute class. Multiple devices, mixed classes, and unknown classes are rejected
until the runner can bind execution and memory accounting to a selected device.
Operator-provided primary CUDA binaries use their own measured build identities
and runtime probes. If a
dedicated CUDA wheel is already cached, set `SKULK_AUDIO_CPP_CUDA_BIN` to the
operator binary as well; startup cache rehydration otherwise prefers that
dedicated build over a primary-only override.
For AMD, node resources include a PCI chip class such as
`amd:pci-1002-1586`, allowing a claim to cover the qualified hardware class
without identifying a specific node.
On GB10, the NVML memory reading may be unavailable. Skulk uses CUDA's live
device-memory reading and admits the shared CPU/GPU pool only within host-RAM
headroom and its unified-memory working-set limit. If neither memory query
succeeds, GPU music placement waits for usable capacity instead of guessing.
The [GB10 CUDA qualification record](audio-cpp-gb10-qualification.md) identifies
the exact package, model cards, hardware class, music API checks, and published
signed support claims for ACE-Step and MiniMax.

`SKULK_AUDIO_CPP_SPECS_DIR` points to its v0.8.2 model specs when they are not
beside the binary in the package layout. Skulk checks both required spec
digests before advertising the engine or loading a model. Both override paths
must be absolute. On restart, a
previously installed package is restored from its verified cache without a
download, including on offline nodes.

`SKULK_AUDIO_CPP_BACKENDS` can restrict advertised compute lanes. Check node
capability conflicts and engine build inventory when an override or native
library is incompatible. A CPU-capable package never implies that a given
model is qualified on that machine.
ACE-Step CPU placement reserves 10 GiB of working buffers in addition to its
weight estimate and ordinary runtime overhead. This covers the higher measured
memory demand during generation; a node that can hold the weights alone may
still lack enough memory to mount it.
The Linux wheels require glibc 2.35 or newer, `libstdc++.so.6`, and
`libgomp.so.1`; the node probe reports a missing loader dependency instead of
advertising the engine. They do not embed GPU driver libraries.

The selected model runs in one supervised loopback server with one active
generation. CPU inference uses up to eight usable threads, reserving one core
when possible; accelerator inference keeps one CPU thread. This setting does
not increase the number of simultaneous generations. Submit `/v1/music`, poll the returned ID, and download its WAV
from the accepting API node. The card controls lyric requirements and duration
bounds. `seconds` is a target or budget; MiniMax may produce a different actual
duration, which the completed job reports. WAV results are limited to 64 MiB
and retained for up to 24 hours. Cancel or delete a job through the music API;
download any result you need to keep. See [Music generation](api-guide.md#music-generation).

## Speech and application integration

Speech uses the same placement and model-store lifecycle as text, with distinct
cards and runners. Voice catalogs, bundled reference profiles, uploaded reference
audio, streaming and realtime support are model-specific. Start with
[Speech providers and realtime transcription](speech-fabric-realtime.md).

Two engines serve speech, and the API is the same on both. Macs run the MLX
build of a model through `mlx_audio`. Linux nodes with an AMD or NVIDIA GPU, or
with only a CPU, run the audio.cpp GGUF build of a model through
`audio_cpp_speech`: the node starts a local audio.cpp server for the model and
sends each request to it. A model card names which engine its files are for,
so the Apple build and the GGUF build of one model are two cards.

The speech server is a separate package from the audio.cpp music engine, built
from a later audio.cpp release with the speech model families (Qwen3-TTS, Fish
Audio, Parakeet TDT, Canary and Voxtral Realtime). Installing it never changes
the music engine. A node installs the package the first time a speech model is
placed on it, once a package is published for its platform and GPU. To use a
server you built yourself, set `SKULK_AUDIO_CPP_SPEECH_BIN` to its path, or
`SKULK_AUDIO_CPP_SPEECH_VULKAN_BIN` or `SKULK_AUDIO_CPP_SPEECH_CUDA_BIN` for
one GPU lane; it must be built from the same audio.cpp release and have that
release's `model_specs` directory beside its `bin` directory (or named by
`SKULK_AUDIO_CPP_SPEECH_SPECS_DIR`).

What differs on this engine:

- It holds one copy of the model. A transcription model that also streams
  switches between its whole-file and streaming modes on demand, and the first
  request after a switch waits for a reload.
- Translation is not available.
- Uploads that are not WAV, the bundled reference voices, and MP3, FLAC, Ogg
  or Opus responses are converted with ffmpeg. Skulk installs one; a system
  `ffmpeg` on the `PATH` is used first.
- Cancelling a request that is not streaming restarts the model's server,
  because the server cannot stop a computation it has started.

Applications can use the HTTP APIs directly. Extensions can call typed Fabric
providers, including `tts`, `stt`, `stt.realtime` and `vad`, with admission,
cancellation and streaming contracts. [Extensions](extensions.md) describes that
integration boundary; [Talk to Skulk](steward.md) describes the resident cluster
conversation built on these capabilities.
