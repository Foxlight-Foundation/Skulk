"""Pinned engine artifact manifest (#614 Phase 3).

Skulk manages engine binaries the way it manages models: pinned known-good
versions, checksums recorded in-repo, fetched on demand and verified before
use. A new user never builds llama.cpp.

The pin is a specific upstream llama.cpp release tag whose official prebuilt
Linux artifacts we resolve by platform, architecture, and compute variant.
The pinned release publishes Linux CPU, Vulkan, ROCm, and (since b11669) CUDA
builds. Skulk consumes only CPU and Vulkan: the Vulkan build drives both AMD
(RADV, fleet-proven) and NVIDIA GPUs through their Vulkan ICDs, so it is the
GPU default. The upstream Linux ROCm archive stays unconsumed until a ROCm lane
is qualified on real hardware, and the upstream Linux CUDA archives (built on
Ubuntu 24.04) stay unconsumed because the Foxlight CUDA wheel remains the
qualified CUDA lane. macOS
provisions nothing (in-process MLX owns that platform), and vLLM remains the
first-class CUDA serving path.

Pinning beats "latest" for supply-chain and behavior stability both: the
checksums below make substitution loud, and an upstream behavior change (the
kind that broke pooled HTTP clients in newer builds) arrives only when the pin
is deliberately advanced and re-validated.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import Final, Literal, final

from pydantic import ConfigDict

from skulk.utils.pydantic_ext import CamelCaseModel

LLAMA_SERVER_PIN: Final = "b12977"
"""The pinned upstream llama.cpp release tag for managed llama-server builds.

This is the build behind upstream's stable ``v1.1.1`` release (2026-12-04).
Upstream flags every ``b``-tag as a prerelease and publishes binaries only
there, so the pin is resolved through the stable release's ``nightly-tag.txt``
rather than taken from the moving head. It carries everything the previous
``b11669`` pin (stable ``v0.7.0``) provided and adds five stable releases:
newer model architectures (Qwen4-35B-A3B, DeepSeek V4.1 Flash, Mistral Large
4, MiniMax-M3.1, Inkling 2, LFM3, Kimi-K3.1-Pro, MiniCPM5 MoE), FP8 and FP4
tensor formats, cheaper unified KV for several slots, token-aware chat
parsing, and the ``v1.0.0`` server security fixes. From ``v1.1.0`` the DFlash
family is four modes (``draft-dflash``, ``draft-dflash2``, ``draft-dspark``,
``draft-lilicorr``); the two Skulk passes, ``draft-mtp`` and ``draft-dflash``,
keep their names. The RPC protocol has changed between pins before (the
b10434 window), so ``llama-server`` and every ``ggml-rpc-server`` donor must
always advance together. Advance deliberately, re-recording checksums and
re-running the fresh-box gauntlet.
"""

LLAMA_SERVER_CUDA_MIN_REVISION: Final = 0
"""Minimum CUDA packaging revision for the current engine pin.

Revision 0 is acceptable for this pin because its first packaging is built by
the corrected workflow: the wheel declares NCCL and compiles with
``GGML_NATIVE=OFF``, the two defects that forced revision 1 of the previous
pin. Raise it deliberately if a packaging defect is found in a published
revision of this pin, so installs and runtime selection refuse that revision.
"""

EngineVariant = Literal["cpu", "vulkan", "rocm", "cuda", "metal"]
"""Compute variant of a managed llama-server build.

``metal`` is the upstream macOS arm64 build (Metal shaders embedded, its
dylibs resolved beside the binary through ``@loader_path``). It serves the
embedding lane on Apple Silicon; MLX keeps serving chat there.

``cuda`` is delivered only by the Foxlight wheel; the upstream Linux CUDA
archives this pin also publishes are not consumed. Upstream likewise publishes
a Linux ROCm x86_64 archive, which Skulk does not consume: AMD nodes stay on the
fleet-qualified Vulkan wheel or
archive until a ROCm lane is qualified on real Strix hardware. NVIDIA nodes fall through from the
CUDA wheel to Vulkan when necessary (bare-metal drivers ship a working Vulkan
ICD; compute-only container drivers generally do not)."""


@final
class EngineArtifact(CamelCaseModel):
    """One downloadable pinned engine build with its integrity checksum."""

    model_config = ConfigDict(frozen=True)

    asset_name: str
    """Release asset filename."""

    sha256: str
    """Hex SHA-256 of the archive; verification failure aborts provisioning."""

    url_override: str | None = None
    """Full download URL for artifacts not hosted on the upstream release
    (e.g. the Foxlight-built Linux CUDA build, which upstream does not
    publish). ``None`` resolves against the upstream llama.cpp release."""

    def url(self) -> str:
        """The download URL for this artifact."""
        if self.url_override is not None:
            return self.url_override
        return (
            "https://github.com/ggml-org/llama.cpp/releases/download/"
            f"{LLAMA_SERVER_PIN}/{self.asset_name}"
        )


# (machine, variant) -> artifact. ``platform.machine()`` separates the
# platforms: Linux reports ``x86_64``/``aarch64``, Apple Silicon macOS reports
# ``arm64``. Checksums are the upstream release asset digests, recorded
# 2026-12-05 from the release API (the macOS archive also by download, size
# 17,066,377).
LLAMA_SERVER_ARTIFACTS: Final[dict[tuple[str, EngineVariant], EngineArtifact]] = {
    ("x86_64", "cpu"): EngineArtifact(
        asset_name=f"llama-{LLAMA_SERVER_PIN}-bin-ubuntu-x64.tar.gz",
        sha256="59087e9af2e630a53bc41949c297b69a34d8c2b5aa6b60e1aa1fe11804d0a76b",
    ),
    ("x86_64", "vulkan"): EngineArtifact(
        asset_name=f"llama-{LLAMA_SERVER_PIN}-bin-ubuntu-vulkan-x64.tar.gz",
        sha256="0c594d3959fc30b3bec61f7a6a488552bc78d97f3793ebd9e96400a4c168381a",
    ),
    ("aarch64", "cpu"): EngineArtifact(
        asset_name=f"llama-{LLAMA_SERVER_PIN}-bin-ubuntu-arm64.tar.gz",
        sha256="529eec8ca95e3efda5bfe0adc5d9b14ea034dfeb43d6916028f75e74aa071b8d",
    ),
    ("aarch64", "vulkan"): EngineArtifact(
        asset_name=f"llama-{LLAMA_SERVER_PIN}-bin-ubuntu-vulkan-arm64.tar.gz",
        sha256="de471cf4f19b56cf41e08ea224ab821977a5d04073e493719e1b37fea0148611",
    ),
    ("arm64", "metal"): EngineArtifact(
        asset_name=f"llama-{LLAMA_SERVER_PIN}-bin-macos-arm64.tar.gz",
        sha256="3eca6041c3a4e1a42c56136c34b88c55f5dc52028b8947f3e688548de1d7b1c9",
    ),
}

# Windows release bundles for ``sys.platform == "win32"``, keyed by normalized
# ``(architecture, variant)`` where architecture comes from ``host_architecture``
# (``x86_64`` or ``aarch64``). Each entry is a tuple of archives extracted into
# one directory: the CUDA variants pair the server archive with upstream's
# companion ``cudart-llama-*`` runtime archive so ``cublas`` and ``cudart`` DLLs
# resolve beside ``llama-server.exe`` without a host CUDA Toolkit install.
WINDOWS_LLAMA_SERVER_ARTIFACTS: Final[
    dict[tuple[str, EngineVariant], tuple[EngineArtifact, ...]]
] = {
    ("x86_64", "cpu"): (
        EngineArtifact(
            asset_name=f"llama-{LLAMA_SERVER_PIN}-bin-win-cpu-x64.zip",
            sha256="1c61e1b217253870cd32b1f8b066c8d9873776b30a3f26720f33468361dd78f8",
        ),
    ),
    ("x86_64", "vulkan"): (
        EngineArtifact(
            asset_name=f"llama-{LLAMA_SERVER_PIN}-bin-win-vulkan-x64.zip",
            sha256="7eb25d19b6279242eadcd6bca45a1ffb2660b7de7fe074014ae6e2dc739c511f",
        ),
    ),
    ("x86_64", "cuda"): (
        EngineArtifact(
            asset_name=f"llama-{LLAMA_SERVER_PIN}-bin-win-cuda-12.4-x64.zip",
            sha256="0a95aeee1a1289fb88b982f40885d9a404a5d924d127c8f8b75e6242a24a9591",
        ),
        EngineArtifact(
            asset_name="cudart-llama-bin-win-cuda-12.4-x64.zip",
            sha256="8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6",
        ),
    ),
    ("aarch64", "cpu"): (
        EngineArtifact(
            asset_name=f"llama-{LLAMA_SERVER_PIN}-bin-win-cpu-arm64.zip",
            sha256="623c2062368a14660c16d837c6b9c71e36981f21ed0bb80e226ac631552f0782",
        ),
    ),
    ("aarch64", "vulkan"): (
        EngineArtifact(
            asset_name=f"llama-{LLAMA_SERVER_PIN}-bin-win-vulkan-arm64.zip",
            sha256="11536dfbebeeecb78a628d7d25cc21cc620f685e90d1493b8cbf334078f79563",
        ),
    ),
    ("aarch64", "cuda"): (
        EngineArtifact(
            asset_name=f"llama-{LLAMA_SERVER_PIN}-bin-win-cuda-13.5-arm64.zip",
            sha256="fa95776ed7ee6ddcec7d795f67a41f6d93e021c6e82b1b3d68dfc81d66429444",
        ),
        EngineArtifact(
            asset_name="cudart-llama-bin-win-cuda-13.5-arm64.zip",
            sha256="f89e7b2457f627d052dd99f42205ddfd01964454809754cdc649cffc74320dca",
        ),
    ),
}


# --- ComfyUI (served video engine) --------------------------------------------

COMFY_PIN: Final = "40c4fcdf513a4523e39d54a9d391908af8df8171"
"""The pinned ComfyUI commit for managed installs: release v0.35.0 (2026-09-09).

Native MiniMax H3 support landed in v0.30.0; this release follows the H3
denoise-mask fix (421a1c2, 2026-09-08) and carries the model patch loader
the ControlNet union companion needs. Advance deliberately: bump the pin,
re-record the torch wheel set if it moves, and rerun the engine battery.
"""

COMFY_REPOSITORY: Final = "https://github.com/comfyanonymous/ComfyUI.git"
"""Upstream repository the managed checkout clones at the pin."""

COMFY_ARCHIVE_URL: Final = (
    f"https://codeload.github.com/comfyanonymous/ComfyUI/tar.gz/{COMFY_PIN}"
)
"""Immutable GitHub tarball fallback when ``git`` is absent (e.g. Windows MSI)."""

COMFY_ARCHIVE_SHA256: Final = (
    "df298b3baa82f1bd633b56ac9ccf230cdbe96abb1d66a96acb5f20e8fd8b20cb"
)
"""Exact SHA-256 of :data:`COMFY_ARCHIVE_URL` at :data:`COMFY_PIN`."""

COMFY_PYTHON: Final = "3.13"
"""Interpreter the managed environment is created with; the wheel set below
is recorded for its ``cp313`` tags."""


@final
class PinnedWheel(CamelCaseModel):
    """One exact wheel from a package index with its integrity checksum."""

    model_config = ConfigDict(frozen=True)

    name: str
    """Distribution name."""

    version: str
    """Exact version including any local tag (``2.14.0+cu130``)."""

    filename: str
    """Wheel filename as published."""

    sha256: str
    """Hex SHA-256 of the wheel; passed to the installer as a required hash."""

    index: str
    """Directory URL the filename resolves against."""

    channel: str | None = None
    """Simple-index root for later resolver passes when it differs from ``index``
    (AMD's channel keeps one directory per package; the PyTorch index is flat)."""

    def url(self) -> str:
        """The download URL for this wheel."""
        return f"{self.index.rstrip('/')}/{self.filename}"

    def requirement(self) -> str:
        """A hashed direct-URL requirement line."""
        return f"{self.name} @ {self.url()} --hash=sha256:{self.sha256}"

    def constraint(self) -> str:
        """An exact version constraint for later resolver passes."""
        return f"{self.name}=={self.version}"


_PYTORCH_CU130_INDEX: Final = "https://download.pytorch.org/whl/cu130"
_AMD_ROCM_STABLE_INDEX: Final = "https://stable.repo.amd.com/rocm/whl-next"
"""AMD's stable ROCm release channel (TheRock multi-arch builds): torch is a
host wheel plus a per-architecture device package on top of the ``rocm``
runtime packages, all versioned together. gfx1151 is a supported target."""


def _pytorch_wheel(
    name: str, version: str, local: str, index: str, machine: str, sha256: str
) -> PinnedWheel:
    return PinnedWheel(
        name=name,
        version=f"{version}+{local}",
        filename=f"{name}-{version}%2B{local}-cp313-cp313-manylinux_2_28_{machine}.whl",
        sha256=sha256,
        index=index,
    )


def _cu130(name: str, version: str, machine: str, sha256: str) -> PinnedWheel:
    return _pytorch_wheel(name, version, "cu130", _PYTORCH_CU130_INDEX, machine, sha256)


def _win_cu130(name: str, version: str, sha256: str) -> PinnedWheel:
    return PinnedWheel(
        name=name,
        version=f"{version}+cu130",
        filename=f"{name}-{version}%2Bcu130-cp313-cp313-win_amd64.whl",
        sha256=sha256,
        index=_PYTORCH_CU130_INDEX,
    )


def _amd(name: str, version: str, filename: str, sha256: str) -> PinnedWheel:
    """One artifact from AMD's stable channel; filenames follow no single pattern there."""
    return PinnedWheel(
        name=name,
        version=version,
        filename=filename,
        sha256=sha256,
        index=f"{_AMD_ROCM_STABLE_INDEX}/{name}",
        channel=_AMD_ROCM_STABLE_INDEX,
    )


def wheel_set_digest(wheels: Sequence[PinnedWheel]) -> str:
    """Content identity of one wheel set: the SHA-256 over its wheel digests.

    A managed install is keyed by the ComfyUI pin and this digest together,
    so a wheel-set change without a pin change reprovisions instead of
    silently reusing an environment built on different torch builds.
    """
    return hashlib.sha256(
        "".join(sorted(wheel.sha256 for wheel in wheels)).encode()
    ).hexdigest()


COMFY_ROCM_PCI_DEVICE_IDS: Final[frozenset[str]] = frozenset({"1002:1586"})
"""AMD GPUs the recorded ROCm wheel set can drive (Strix Halo, gfx1151).

The ROCm torch build is compiled for one GPU architecture, so any other AMD GPU
would install several gigabytes that cannot render. Extend this only with a
qualified wheel set for the new architecture.
"""

COMFY_INSTALL_FREE_BYTES: Final = 15 * 1024**3
"""Free space required beside the engines directory before installing ComfyUI.

A finished install measures about 7 GB; the installer's download cache holds the
torch wheel set while it installs, so the check leaves room for both.
"""

# (machine, variant) -> the torch wheel set installed into the managed
# ComfyUI environment, for sys.platform == "linux" and cp313. The CUDA
# lane's checksums are the PyTorch index's own link digests, recorded
# 2026-09-10 from download.pytorch.org/whl/cu130; CUDA 13.0 wheels need a
# 580-series or newer driver. The ROCm lane uses AMD's stable ROCm 10.0.0
# channel (digests recorded 2026-09-11 by downloading each artifact and
# hashing it; that index publishes no digests): torch plus its gfx1151 device
# packages, torchvision and torchaudio, triton, and the ``rocm`` runtime
# packages (core, libraries, and the gfx1151 device libraries), which bundle
# the HIP runtime so the host needs only the amdgpu kernel driver. The
# PyTorch-index rocm7.2 wheels were retired from this lane because their
# gfx1151 BLAS libraries lack GEMM solutions that image-conditioned prompts
# reach (recorded in the video initiative's M3 battery). Published for
# x86_64 only.
COMFY_TORCH_WHEELS: Final[dict[tuple[str, EngineVariant], tuple[PinnedWheel, ...]]] = {
    ("aarch64", "cuda"): (
        _cu130(
            "torch",
            "2.14.0",
            "aarch64",
            "20ec4bb8944a847dee60e6d5536b415670dd5403342f36dbe08a6be5bf582e08",
        ),
        _cu130(
            "torchvision",
            "0.29.0",
            "aarch64",
            "bfecf363f1c2f99e273405d9f15b647d6d51afaa20174803452f9a1071af666c",
        ),
        _cu130(
            "torchaudio",
            "2.11.0",
            "aarch64",
            "23498b01097648e304e78d6495a9f5bdce8441a802afc3025e2561973d74c025",
        ),
    ),
    ("x86_64", "cuda"): (
        _cu130(
            "torch",
            "2.14.0",
            "x86_64",
            "745010695e0458d6f28accb697b5371b6fd245aa8696530165f972cd126bbd8d",
        ),
        _cu130(
            "torchvision",
            "0.29.0",
            "x86_64",
            "360f048dd21a2c23f12af210962d4bd23321da32410a67fac98ef1e22fd2bc21",
        ),
        _cu130(
            "torchaudio",
            "2.11.0",
            "x86_64",
            "e9c07cfdab691454092ff12d21dd1407a4bb8ad081d38f222cf6fcf6abcc18c8",
        ),
    ),
    ("x86_64", "rocm"): (
        _amd(
            "rocm",
            "10.0.0",
            "rocm-10.0.0.tar.gz",
            "65b5982249612a310135f5e061b9f28909e8ad718a1ddb3f1abba92298b7216b",
        ),
        _amd(
            "rocm-bootstrap",
            "0.1.0",
            "rocm_bootstrap-0.1.0-py3-none-any.whl",
            "33e3d4dad086b1f0e06bc049a618ca874d4fb72f758fff00676e23d2a644b652",
        ),
        _amd(
            "rocm-sdk-core",
            "10.0.0",
            "rocm_sdk_core-10.0.0-py3-none-linux_x86_64.whl",
            "3bf4a72d11aa2a4ee1e90572c73630f937d38c1b7af4dda45b483b54655138a7",
        ),
        _amd(
            "rocm-sdk-libraries",
            "10.0.0",
            "rocm_sdk_libraries-10.0.0-py3-none-linux_x86_64.whl",
            "bbe83a550cb8ceeb306abf6d57df6617857a1b19384549526db2ec81a4374e57",
        ),
        _amd(
            "rocm-sdk-device-gfx1151",
            "10.0.0",
            "rocm_sdk_device_gfx1151-10.0.0-py3-none-linux_x86_64.whl",
            "ec705df531e523777a5cd47b2dfadb2272935927c46c122effb11fcdcedb73d0",
        ),
        _amd(
            "triton",
            "3.8.0+git4cff872c.rocm10.0.0",
            "triton-3.8.0%2Bgit4cff872c.rocm10.0.0-cp313-cp313-linux_x86_64.whl",
            "874f41046c50f84392c8481f074a2f96cfc1dc44a9b05e162246cb7f9175e588",
        ),
        _amd(
            "torch",
            "2.13.0+rocm10.0.0",
            "torch-2.13.0%2Brocm10.0.0-cp313-cp313-linux_x86_64.whl",
            "28cbb1dda100903127a02b7cca39742972b57c383f79e60b103617a2d0b7a064",
        ),
        _amd(
            "amd-torch-device-gfx1151",
            "2.13.0+rocm10.0.0",
            "amd_torch_device_gfx1151-2.13.0%2Brocm10.0.0-cp313-cp313-linux_x86_64.whl",
            "33dfb69b1d6d89127aec416d2891b205ed31d7ffb0a106aa45a54da7afd0c01d",
        ),
        _amd(
            "amd-torch-device-gfx115x",
            "2.13.0+rocm10.0.0",
            "amd_torch_device_gfx115x-2.13.0%2Brocm10.0.0-cp313-cp313-linux_x86_64.whl",
            "44b27db9d540e589f2b17a78ca227a832f70c95ff7f476927507fbda92b524e5",
        ),
        _amd(
            "torchvision",
            "0.28.0+rocm10.0.0",
            "torchvision-0.28.0%2Brocm10.0.0-cp313-cp313-linux_x86_64.whl",
            "2cacf4672d025c1c24871cb4f7bdd40cc0ed073cb0458b89d665e47c2cc251be",
        ),
        _amd(
            "amd-torchvision-device-gfx1151",
            "0.28.0+rocm10.0.0",
            "amd_torchvision_device_gfx1151-0.28.0%2Brocm10.0.0-cp313-cp313-linux_x86_64.whl",
            "847738fbb85db7e3cd6e711565a314bd145e71bb15f3b9271004b9821d18f234",
        ),
        _amd(
            "torchaudio",
            "2.11.0.2+rocm10.0.0",
            "torchaudio-2.11.0.2%2Brocm10.0.0-cp313-cp313-linux_x86_64.whl",
            "7b5a98831486138582b67127e50ecb21576acbf9d85d343205847c966d1ea3ab",
        ),
    ),
}

WINDOWS_COMFY_TORCH_WHEELS: Final[
    dict[tuple[str, EngineVariant], tuple[PinnedWheel, ...]]
] = {
    ("x86_64", "cuda"): (
        _win_cu130(
            "torch",
            "2.14.0",
            "a980c9af25fbe3f5d8cf3880dd66628bcb45ad5aaf82ee380fd04f35d5e2e96b",
        ),
        _win_cu130(
            "torchvision",
            "0.29.0",
            "6bb807fed6bf019235429042fcc97bb018361b6dd0de2513073928a92a2574ab",
        ),
        _win_cu130(
            "torchaudio",
            "2.11.0",
            "ce09a7b144b7982b46c8fe399cf5f91d43dda571e9d6ddba67e928567551f614",
        ),
    ),
}


def normalize_comfy_machine(machine: str) -> str:
    """Normalize OS-specific machine spellings (``AMD64``, ``ARM64``) to manifest keys."""
    lowered = machine.strip().lower()
    if lowered in ("x86_64", "amd64"):
        return "x86_64"
    if lowered in ("aarch64", "arm64"):
        return "aarch64"
    return lowered


def comfy_torch_wheels_for_platform(
    platform_name: str,
) -> dict[tuple[str, EngineVariant], tuple[PinnedWheel, ...]]:
    """Return the pinned ComfyUI torch wheel table for ``platform_name``."""
    if platform_name == "win32":
        return WINDOWS_COMFY_TORCH_WHEELS
    return COMFY_TORCH_WHEELS
