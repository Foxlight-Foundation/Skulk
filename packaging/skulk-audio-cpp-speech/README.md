# audio.cpp speech engine packages

Skulk serves speech models on Linux and Windows AMD, Intel, NVIDIA, and CPU
nodes through [audio.cpp](https://github.com/0xShug0/audio.cpp), started as a
local server beside the worker. This directory builds that server into three
wheels per host platform (`manylinux_2_35_x86_64`, `manylinux_2_35_aarch64`, and
`win_amd64`), one per compute backend:

| Distribution | Backend |
|---|---|
| `skulk-audio-cpp-speech-cpu` | CPU |
| `skulk-audio-cpp-speech-vulkan` | Vulkan (AMD, Intel and other GPUs with a Vulkan driver) |
| `skulk-audio-cpp-speech-cuda` | NVIDIA CUDA 12 |

They are separate from the music engine packages (`skulk-audio-cpp-cpu`,
`-vulkan`, `-cuda`), which are built from an earlier audio.cpp revision with
music families only. Installing a speech package never replaces a music
package, and the music packages are not rebuilt when this pin moves.

## What is pinned

[`pin.json`](pin.json) is the single source for the build:

- `source_revision`: the exact audio.cpp commit.
- `package_version`: the wheel version. Bump the `.postN` part for any change
  to the bytes at the same source revision; published filenames are never
  reused.
- `families`: the model families compiled into the server. A family not listed
  here cannot be loaded by the packaged server.
- `model_spec_sha256`: the SHA-256 of each family's model spec at that commit.
- `licenses`: the license texts copied from that commit into the wheel.

Skulk's provisioning code records the published wheels by filename and
SHA-256 and checks an installed server against the same revision and spec
digests.

## Building

The [`audio-cpp-speech-engine-wheel`](../../.github/workflows/audio-cpp-speech-engine-wheel.yml)
workflow builds every wheel on a pull request that touches this directory, on a
push to `dev` or an `initiative/` branch that does, and on a manual run. It
checks out the pinned commit, builds `audiocpp_server` with only the listed
families, runs `--version` and `--list-devices`, and then calls
[`assemble.py`](assemble.py), which fills the files under `template/` for the
variant and refuses a checkout or a model spec that differs from the pin.

A wheel built by the workflow is a candidate. It is not published and Skulk
does not install it.

## Publishing

Publication never rebuilds. A manual run of the workflow with `publish=true`,
the `publish_run_id` of an earlier successful run, and `publish_sha256` (a JSON
object mapping each wheel filename to its SHA-256) checks the named files with
`scripts/verify_audio_cpp_speech_promotion.py`, verifies that each was attested
by this workflow at the commit the source run started from, and uploads those
exact bytes to the Foxlight wheel index. Only the named wheels are published.
The source run must be a push or a manual run: a pull request run attests a
temporary merge commit, so its wheels are for trying out, not for publishing.

The Linux CUDA wheel links the CUDA 12 runtime, cuBLAS, NCCL and the NVIDIA
driver library and does not carry them, like the music engine's Linux CUDA
wheel; Skulk finds them on the host's loader path or in the NVIDIA packages of
its own Python environment. The Windows CUDA wheel bundles the non-driver CUDA
runtime and cuBLAS DLLs (`cudart64_12.dll`, `cublas64_12.dll`,
`cublasLt64_12.dll`) under `lib/`, leaving only `nvcuda.dll` to the host
NVIDIA display driver.

Publish a wheel after it has loaded and run the speech models on the hardware
it is built for, then record its filename and digest in Skulk's provisioning
code.

## Not built

macOS. Macs serve speech through `mlx_audio`.
