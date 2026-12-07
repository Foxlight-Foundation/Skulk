"""Prepare immutable native image wheels only for accepted model placements."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import zipfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, cast, final

import httpx
from filelock import FileLock
from filelock import Timeout as FileLockTimeout
from packaging.tags import platform_tags
from pydantic import AliasChoices, ConfigDict, Field

from skulk.provisioning.llama_server import AUTOPROVISION_OPT_OUT_ENV
from skulk.shared.constants import SKULK_ENGINES_DIR
from skulk.utils.pydantic_ext import FrozenModel

if TYPE_CHECKING:
    from skulk.shared.types.node_facts import NodeFacts

SOURCE_REVISION: Final = "b13a48219d5cdf408edcb93da6cd69b612ed03d3"
# The previous source implements the same hardened protocol. Operator builds
# were supported before this upgrade and still bind readiness to measured bytes;
# replacing a managed default must not revoke their explicit binary override.
COMPATIBLE_PROBE_SOURCES: Final = frozenset({
    SOURCE_REVISION,
    "8cd731e7b4667eb8f40a153315b9a7125d09a58d",
    "d637cfb935feb2254898a8f1524046c958f3df80",
})
SERVER_PATCH_SHA256: Final = (
    "faf5b4dfefa56846ec7c97d3924c45a06097801f295d0fda8b77e3e44ca78228"
)
BINARY_ENV: Final = "SKULK_STABLE_DIFFUSION_CPP_BIN"
ImageCompute = Literal["metal", "cuda", "vulkan", "rocm"]
CpuInstruction = Literal["avx", "avx2", "bmi2", "f16c", "fma", "sse4_2"]
_INSTALL_LOCK = threading.Lock()
_MAX_PACKAGE_BYTES = 1024 * 1024 * 1024
_MAX_EXPANDED_BYTES = 2 * 1024 * 1024 * 1024
_DEVICE_COMPUTES: Final[dict[str, ImageCompute]] = {
    "MTL": "metal",
    "CUDA": "cuda",
    "VULKAN": "vulkan",
    "HIP": "rocm",
    "ROCM": "rocm",
}


@final
class StableDiffusionCppWheel(FrozenModel):
    """One published engine package, independently pinned before it is installable."""

    source_revision: str = Field(
        default=SOURCE_REVISION,
        pattern=r"^[0-9a-f]{40}$",
        description="Immutable native source revision, also used by the managed cache path.",
    )
    filename: str = Field(
        pattern=r"^skulk_stable_diffusion_cpp_(?:metal|cuda|vulkan|rocm)-[a-zA-Z0-9_.]+-py3-none-[a-zA-Z0-9_]+\.whl$",
        description="Immutable wheel filename on the Foxlight engine index.",
    )
    sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$", description="Expected complete wheel digest."
    )
    binary_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$", description="Expected native executable digest."
    )
    payload_sha256: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
        description="Complete managed executable/runtime identity; absent for legacy candidates.",
    )
    size_bytes: int | None = Field(
        default=None,
        ge=1,
        le=3 * 1024**3,
        description="Exact bounded wheel size, including bundled GPU runtime libraries.",
    )
    expanded_size_bytes: int | None = Field(
        default=None,
        ge=1,
        le=8 * 1024**3,
        description="Exact bounded runtime payload size needed during installation.",
    )
    compute: ImageCompute = Field(
        description="Compiled GPU backend; CPU-only builds are not deliverable."
    )
    system: Literal["darwin", "linux", "windows"] = Field(
        description="Supported host operating system."
    )
    architecture: Literal["arm64", "aarch64", "x86_64"] = Field(
        description="Native host architecture."
    )
    qualified_hardware_classes: frozenset[str] = Field(
        default=frozenset(),
        validation_alias=AliasChoices("qualified_hardware_classes", "hardware_classes"),
        description="Observed qualification hardware; informational and never package eligibility.",
    )
    gpu_targets: tuple[str, ...] = Field(
        default=(),
        description="Actual compiled CUDA or HIP targets; empty for vendor-neutral GPU backends.",
    )
    required_cpu_features: frozenset[CpuInstruction] = Field(
        default=frozenset(),
        description="CPU instructions required by the package's compiled helper kernels.",
    )

    @property
    def prefix(self) -> str:
        """Return the wheel's fixed runtime payload directory."""
        return f"skulk_stable_diffusion_cpp_{self.compute}/"

    @property
    def binary_relpath(self) -> str:
        """Return the platform executable relative path inside the wheel prefix."""
        return "bin/sd-server.exe" if self.system == "windows" else "bin/sd-server"

    @property
    def build_identity(self) -> str:
        """Return executable-bound build truth, independent of user declarations."""
        return f"stable_diffusion_cpp@sha256:{self.payload_sha256 or self.binary_sha256}"

    @property
    def url(self) -> str:
        """Return the append-only package channel location."""
        return f"https://wheels.foxlight.ai/wheels/{self.filename}"


# Published bytes remain immutable. Test hardware is evidence; installation is
# governed by host ABI and actual compiled requirements, independently of tests.
PUBLISHED_WHEELS: Final[tuple[StableDiffusionCppWheel, ...]] = (
    StableDiffusionCppWheel(
        source_revision="b13a48219d5cdf408edcb93da6cd69b612ed03d3",
        filename="skulk_stable_diffusion_cpp_metal-0.1.0.post3-py3-none-macosx_15_0_arm64.whl",
        sha256="78718cefeb5acecd609307956c93bc47ec9fb8397a2c873ae27c553ee673375d",
        binary_sha256="69967aeb558aeb921f9ba10950676e9fcc09f7efe609a71b0f386cfdd75c68fb",
        payload_sha256="ee57be8f98f5a918d5fb8ccf0af8bba498dfc2fd6c13f2dce81b0e81354a6133",
        size_bytes=17095041,
        expanded_size_bytes=45856168,
        compute="metal",
        system="darwin",
        architecture="arm64",
        qualified_hardware_classes=frozenset(["apple:apple-m4"]),
        required_cpu_features=frozenset([]),
    ),
    StableDiffusionCppWheel(
        source_revision="b13a48219d5cdf408edcb93da6cd69b612ed03d3",
        filename="skulk_stable_diffusion_cpp_cuda-0.1.0.post3-py3-none-manylinux_2_35_aarch64.whl",
        sha256="d55d85b0e2d72170b920eddc34a8ee9ebfb8406b9d4aa87a021c66e9461aaf14",
        binary_sha256="02ce0a94d5e8b88356b93c1c548d409980ac9030c7beb8badfb1bf8e015b2f0f",
        payload_sha256="bd0884d483211f39c263ed629bf9f8510905bb60de00f6708eb0cab9c28a772e",
        size_bytes=544347776,
        expanded_size_bytes=750246580,
        compute="cuda",
        system="linux",
        architecture="aarch64",
        qualified_hardware_classes=frozenset(["nvidia:nvidia-gb10"]),
        gpu_targets=("121a-real",),
        required_cpu_features=frozenset([]),
    ),
    StableDiffusionCppWheel(
        source_revision="b13a48219d5cdf408edcb93da6cd69b612ed03d3",
        filename="skulk_stable_diffusion_cpp_cuda-0.1.0.post3-py3-none-manylinux_2_35_x86_64.whl",
        sha256="411cf22f249e31ab533ed040d5e8fca97dc1c2cf96901d83fa6495fad37893d4",
        binary_sha256="61bce4cf9c80ea49d2ba121792bdee39c8089b85db5b43be75101f980a520b72",
        payload_sha256="7e14661acaaebe61958d2c4e40aabf6071c475f0e776e5088921125000c5f8a4",
        size_bytes=614945480,
        expanded_size_bytes=929202125,
        compute="cuda",
        system="linux",
        architecture="x86_64",
        qualified_hardware_classes=frozenset([]),
        gpu_targets=("80-real", "86-real", "89-real", "90-virtual"),
        required_cpu_features=frozenset(
            ["avx", "avx2", "bmi2", "f16c", "fma", "sse4_2"]
        ),
    ),
    StableDiffusionCppWheel(
        source_revision="b13a48219d5cdf408edcb93da6cd69b612ed03d3",
        filename="skulk_stable_diffusion_cpp_vulkan-0.1.0.post3-py3-none-manylinux_2_35_x86_64.whl",
        sha256="8d074bc484e78e9a13b3c008cfa4437b8b8efb90a38bea9d3104b880b9b3521f",
        binary_sha256="b8406991fbf4a70e61e08e612b18f6f5b12726f56ba8eebc084ba4167d72a838",
        payload_sha256="b755d12fbddd0b715cd459490bf8434f3a9d52ea0c643119677eacc9a70eb8e8",
        size_bytes=29919312,
        expanded_size_bytes=84133852,
        compute="vulkan",
        system="linux",
        architecture="x86_64",
        qualified_hardware_classes=frozenset(["amd:pci-1002-1586"]),
        required_cpu_features=frozenset(
            ["avx", "avx2", "bmi2", "f16c", "fma", "sse4_2"]
        ),
    ),
    StableDiffusionCppWheel(
        source_revision="b13a48219d5cdf408edcb93da6cd69b612ed03d3",
        filename="skulk_stable_diffusion_cpp_rocm-0.1.0.post3-py3-none-manylinux_2_35_x86_64.whl",
        sha256="0bfa0b4c13f7b22acd65583454edbe719970c8c100e2a9ba7a6547c013887c07",
        binary_sha256="cd38cb804df525a6d1f0d709a8361c62229714fb78774bcad83e53229b321970",
        payload_sha256="97b6bf4311ddcf2bf01470785cbf3308300284f351a7edfaab95419b743eea79",
        size_bytes=2172218959,
        expanded_size_bytes=4651454858,
        compute="rocm",
        system="linux",
        architecture="x86_64",
        qualified_hardware_classes=frozenset([]),
        gpu_targets=("gfx942",),
        required_cpu_features=frozenset(
            ["avx", "avx2", "bmi2", "f16c", "fma", "sse4_2"]
        ),
    ),
    StableDiffusionCppWheel(
        source_revision="b13a48219d5cdf408edcb93da6cd69b612ed03d3",
        filename="skulk_stable_diffusion_cpp_vulkan-0.1.0.post4-py3-none-win_amd64.whl",
        sha256="15d50acf32857015a3e6537a7ddd8fdcea850eb90d7cf6ca9f32ee29fa26ca59",
        binary_sha256="78d8f417400e5ea70bebaa8c8deeebfd9bcafec76132bf5e6908cd188c308841",
        payload_sha256="36355c9b23d5b2e537fd1ad954ae5bc1666c3d41f508affe94c57dfb17ddf439",
        size_bytes=27700147,
        expanded_size_bytes=78104332,
        compute="vulkan",
        system="windows",
        architecture="x86_64",
        qualified_hardware_classes=frozenset(["intel:pci-8086-46d4"]),
        required_cpu_features=frozenset(["avx", "avx2", "bmi2", "sse4_2"]),
    ),
    StableDiffusionCppWheel(
        source_revision="b13a48219d5cdf408edcb93da6cd69b612ed03d3",
        filename="skulk_stable_diffusion_cpp_cuda-0.1.0.post4-py3-none-win_amd64.whl",
        sha256="48ad5f833945756da83bf139593b5355c2aacc352e524b1b8cf36c4f3b55daf7",
        binary_sha256="7aff7aec8b0611a66e3ef9a6f68dd625292e5cba3d0fe3c509b816ad2a7c6f5a",
        payload_sha256="f7d72a6559be39c2b7326fce3ef3f0db82767b94d23eafb563bdbc1c118fa3e3",
        size_bytes=659899994,
        expanded_size_bytes=914719738,
        compute="cuda",
        system="windows",
        architecture="x86_64",
        qualified_hardware_classes=frozenset(["nvidia:nvidia-l4"]),
        gpu_targets=("75-real", "80-real", "86-real", "89-real", "90-virtual"),
        required_cpu_features=frozenset(["avx", "avx2", "bmi2", "sse4_2"]),
    ),
)

# Existing placements retain their exact build across source upgrades. These
# immutable packages are restoration choices, never the default for new work.
RETAINED_WHEELS: Final[tuple[StableDiffusionCppWheel, ...]] = (
    StableDiffusionCppWheel(
        source_revision="8cd731e7b4667eb8f40a153315b9a7125d09a58d",
        filename="skulk_stable_diffusion_cpp_metal-0.1.0.post2-py3-none-macosx_15_0_arm64.whl",
        sha256="0c6a2ad81b58520a105f977c24a8d9ac31703e198dd185949504f5480c1e1099",
        binary_sha256="3b7b5014580daee13acc8815bec716991970e7e40ef9e060b738210f4b46937e",
        payload_sha256="f7e3a29c9dd5b2d6447b77306a9ca0e8049ec6ddf3518814046aee047131498c",
        size_bytes=16464676,
        expanded_size_bytes=42422328,
        compute="metal",
        system="darwin",
        architecture="arm64",
        qualified_hardware_classes=frozenset(["apple:apple-m4"]),
        required_cpu_features=frozenset([]),
    ),
    StableDiffusionCppWheel(
        source_revision="8cd731e7b4667eb8f40a153315b9a7125d09a58d",
        filename="skulk_stable_diffusion_cpp_cuda-0.1.0.post2-py3-none-manylinux_2_35_aarch64.whl",
        sha256="3ba5533aaf47731ed4474475269741750535538bfa58d6b18fa726a7b5ee78b2",
        binary_sha256="3ca22f6b7472ffdd2a9641461880d7b7d196a8388fc54db7f9520bb76e7fa306",
        payload_sha256="c41d806ba0ed7ae311540e2909de98efe4933534a260e72ba43440c086ddebd6",
        size_bytes=543410025,
        expanded_size_bytes=748215092,
        compute="cuda",
        system="linux",
        architecture="aarch64",
        qualified_hardware_classes=frozenset(["nvidia:nvidia-gb10"]),
        gpu_targets=("121a-real",),
        required_cpu_features=frozenset([]),
    ),
    StableDiffusionCppWheel(
        source_revision="8cd731e7b4667eb8f40a153315b9a7125d09a58d",
        filename="skulk_stable_diffusion_cpp_cuda-0.1.0.post2-py3-none-manylinux_2_35_x86_64.whl",
        sha256="ddfcd9d6131b5f24abad805e53e75354b577310dc3073837bb02caa6a2d4b282",
        binary_sha256="03e299a8d380daf6d0f8ede70b0c8fe8cb686b85ae56eeb26739fca41db4f7e7",
        payload_sha256="e25169554e631c2b3e8967efd88eade5957876542425220c4feed949c01a18de",
        size_bytes=613436425,
        expanded_size_bytes=926277613,
        compute="cuda",
        system="linux",
        architecture="x86_64",
        qualified_hardware_classes=frozenset([]),
        gpu_targets=("80-real", "86-real", "89-real", "90-virtual"),
        required_cpu_features=frozenset(
            ["avx", "avx2", "bmi2", "f16c", "fma", "sse4_2"]
        ),
    ),
    StableDiffusionCppWheel(
        source_revision="8cd731e7b4667eb8f40a153315b9a7125d09a58d",
        filename="skulk_stable_diffusion_cpp_vulkan-0.1.0.post2-py3-none-manylinux_2_35_x86_64.whl",
        sha256="d4ab2d993db3e5c5eed23273999a1b2ec8f7e2309504bcb5617a07cf8801dcf5",
        binary_sha256="94f619ed0ac2409e15e1efef9b6d8edaf69b5a5ee8cb683684cf3b021a02f792",
        payload_sha256="703ce79d80235ef1a389c686729e784e3168dc229bd18b77d0c2245d29ac3061",
        size_bytes=30825397,
        expanded_size_bytes=86485012,
        compute="vulkan",
        system="linux",
        architecture="x86_64",
        qualified_hardware_classes=frozenset(["amd:pci-1002-1586"]),
        required_cpu_features=frozenset(
            ["avx", "avx2", "bmi2", "f16c", "fma", "sse4_2"]
        ),
    ),
    StableDiffusionCppWheel(
        source_revision="8cd731e7b4667eb8f40a153315b9a7125d09a58d",
        filename="skulk_stable_diffusion_cpp_rocm-0.1.0.post2-py3-none-manylinux_2_35_x86_64.whl",
        sha256="db83255a863031bd0eb5bfb457efd940e7840bd98d7814eece74eaaad52c88f8",
        binary_sha256="8c2b53767eed146768c2439dede5d74b09ac7733a19b8087f3b9163ed195fdac",
        payload_sha256="ce8d24948486b874c8f456e43ec74bcbf0e1713d23b34038db6f37ef5e8e3dbb",
        size_bytes=2170738199,
        expanded_size_bytes=4644532802,
        compute="rocm",
        system="linux",
        architecture="x86_64",
        qualified_hardware_classes=frozenset([]),
        gpu_targets=("gfx942",),
        required_cpu_features=frozenset(
            ["avx", "avx2", "bmi2", "f16c", "fma", "sse4_2"]
        ),
    ),
    StableDiffusionCppWheel(
        source_revision="d637cfb935feb2254898a8f1524046c958f3df80",
        filename="skulk_stable_diffusion_cpp_metal-0.1.0.post1-py3-none-macosx_15_0_arm64.whl",
        sha256="d84428a1073f21a4f40e8eec7610eb44eae86dd45170047473d18a4c568ca939",
        binary_sha256="f0e876810448d30fe1a263bd8053f66b8b97ff20735f6aee9592492c2712abda",
        payload_sha256="201af2888ceeeaaa86a7523023610b91e6ef7644f6b63b3af740c145ff4ace5d",
        size_bytes=16435084,
        expanded_size_bytes=42336264,
        compute="metal",
        system="darwin",
        architecture="arm64",
        qualified_hardware_classes=frozenset(["apple:apple-m4"]),
        required_cpu_features=frozenset([]),
    ),
    StableDiffusionCppWheel(
        source_revision="d637cfb935feb2254898a8f1524046c958f3df80",
        filename="skulk_stable_diffusion_cpp_cuda-0.1.0.post1-py3-none-manylinux_2_35_aarch64.whl",
        sha256="e4f68af1b4bca2041cf40e93ccb40868ea4cf92a660497aa57120e08393f8cfd",
        binary_sha256="d569fe99973f3c4c3b3b6a0bd54593a21c60ec9338d5f62ffc06dc3376720b69",
        payload_sha256="4ecf8709af95fd6429dc64d8f32ef43165b71b4ccd48a571222c56173510c1e9",
        size_bytes=543371268,
        expanded_size_bytes=748018484,
        compute="cuda",
        system="linux",
        architecture="aarch64",
        qualified_hardware_classes=frozenset(["nvidia:nvidia-gb10"]),
        gpu_targets=("121a-real",),
        required_cpu_features=frozenset([]),
    ),
    StableDiffusionCppWheel(
        source_revision="d637cfb935feb2254898a8f1524046c958f3df80",
        filename="skulk_stable_diffusion_cpp_cuda-0.1.0.post1-py3-none-manylinux_2_35_x86_64.whl",
        sha256="6a055d454b7dd90edf2d74e948a4398df123e74129564f51ebd6b4d35a3610ad",
        binary_sha256="56c6f97815b103f6c0477d998ecbcc95f3dda60ef3965969ef9fffd59dbdd9c7",
        payload_sha256="0dcd9be9a5e5607f1edc1b3218e55b7b045ef8fe608dd93341d64a1fefdda4ab",
        size_bytes=613420003,
        expanded_size_bytes=926212077,
        compute="cuda",
        system="linux",
        architecture="x86_64",
        qualified_hardware_classes=frozenset(
            ["nvidia:nvidia-a100-sxm4-80gb", "nvidia:nvidia-geforce-rtx-4090"]
        ),
        gpu_targets=("80-real", "86-real", "89-real", "90-virtual"),
        required_cpu_features=frozenset(
            ["avx", "avx2", "bmi2", "f16c", "fma", "sse4_2"]
        ),
    ),
    StableDiffusionCppWheel(
        source_revision="d637cfb935feb2254898a8f1524046c958f3df80",
        filename="skulk_stable_diffusion_cpp_vulkan-0.1.0.post1-py3-none-manylinux_2_35_x86_64.whl",
        sha256="dbbb89980b894a6ac00e7188f563e10bd01d7d10c9d9a00f88aaa1e57fd6fc96",
        binary_sha256="23d7cf1efeb5d6c966813e15cee4a1b2fbb5c145fd77abbe9b6a8a1f778b273a",
        payload_sha256="9b9984949802fbd0f2b33aa22044bc728c05f252b46ba21da471c4e86c550732",
        size_bytes=30791307,
        expanded_size_bytes=86390804,
        compute="vulkan",
        system="linux",
        architecture="x86_64",
        qualified_hardware_classes=frozenset(["amd:pci-1002-1586"]),
        required_cpu_features=frozenset(
            ["avx", "avx2", "bmi2", "f16c", "fma", "sse4_2"]
        ),
    ),
    StableDiffusionCppWheel(
        source_revision="d637cfb935feb2254898a8f1524046c958f3df80",
        filename="skulk_stable_diffusion_cpp_rocm-0.1.0.post1-py3-none-manylinux_2_35_x86_64.whl",
        sha256="45bec6e5e4df083cbf44eeb81d5f09be5214c323994a4800ae918129e3bb44ff",
        binary_sha256="67122895591407c0f1656bd9d8eb91c1e358e0ad6fe6ea77a154b0834e8ee3c4",
        payload_sha256="46bfe6624f77b43f24bcef1ee2df6ffb2cb461b6ff4fc5bedda4a302998b2759",
        size_bytes=2170695534,
        expanded_size_bytes=4644443682,
        compute="rocm",
        system="linux",
        architecture="x86_64",
        qualified_hardware_classes=frozenset(["amd:pci-1002-74b9"]),
        gpu_targets=("gfx942",),
        required_cpu_features=frozenset(
            ["avx", "avx2", "bmi2", "f16c", "fma", "sse4_2"]
        ),
    ),
)


def _known_wheels() -> tuple[StableDiffusionCppWheel, ...]:
    return PUBLISHED_WHEELS + RETAINED_WHEELS


def _known_wheel_for_build(build: str) -> StableDiffusionCppWheel | None:
    return next(
        (wheel for wheel in _known_wheels()
         if build in {wheel.build_identity, f"stable_diffusion_cpp@sha256:{wheel.binary_sha256}"}),
        None,
    )


def native_image_source_families(source_revision: str) -> tuple[str, ...]:
    """Return implemented families for a recognized source, independent of GPU tests."""
    families = ("qwen_image_21", "qwen_image_21_turbo", "flux_2_klein_4b", "z_image_turbo", "sdxl")
    if source_revision == "d637cfb935feb2254898a8f1524046c958f3df80":
        return families
    families += ("flux_3_klein", "flux_3_klein_base")
    return families + (("moss_image",) if source_revision == "b13a48219d5cdf408edcb93da6cd69b612ed03d3" else ())


def native_image_build_supports_family(
    build: str, family: str, observed_families: Mapping[str, tuple[str, ...]] | None = None,
) -> bool:
    """Check measured implementation provenance; qualification never excludes GPUs.

    A custom executable may explicitly report backported families. Older probes
    inherit their recognized source's implemented families. Unknown legacy facts
    retain compatibility until a fresh probe supplies authoritative provenance.
    """
    if observed_families is not None and build in observed_families:
        return family in observed_families[build]
    wheel = _known_wheel_for_build(build)
    return wheel is None or family in native_image_source_families(wheel.source_revision)


@final
class NativeImageProbe(FrozenModel):
    """Executable identity and actual devices from the hardened native server."""

    source_revision: str = Field(
        description="Source revision reported by the executable."
    )
    model_families: tuple[str, ...] = Field(
        default=(), description="Implemented families from the executable or recognized source provenance."
    )
    binary_sha256: str = Field(description="Measured executable digest.")
    payload_sha256: str | None = Field(
        default=None, description="Verified managed runtime payload identity, when present."
    )
    devices: tuple[str, ...] = Field(
        description="Native non-CPU device names, preserving runtime identifiers."
    )
    computes: tuple[ImageCompute, ...] = Field(
        description="Observed usable GPU compute lanes."
    )

    @property
    def build_identity(self) -> str:
        """Return the identity registry support claims bind."""
        return f"stable_diffusion_cpp@sha256:{self.payload_sha256 or self.binary_sha256}"


class ImageEngineInstallError(RuntimeError):
    """Fail a preparation at an operator-readable stage without advertising readiness."""

    def __init__(self, step: str, detail: str) -> None:
        """Retain the public stage and private diagnostic detail."""
        super().__init__(f"{step}: {detail}")
        self.step = step
        self.detail = detail


def file_sha256(path: Path) -> str:
    """Hash a runtime file without holding its bytes in memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


@final
class NativeCpuRequirements(FrozenModel):
    """Read the compiled CPU requirements from a managed native build manifest."""

    # Other provenance is checked separately by the archive and executable probes.
    model_config = ConfigDict(extra="ignore")

    required_cpu_features: frozenset[CpuInstruction] = Field(
        default=frozenset(),
        description="Required x86 helper instructions; empty for other CPU targets.",
    )
    payload_sha256: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$", description="Canonical member-digest mapping identity."
    )
    members: dict[str, str] = Field(
        default_factory=dict, max_length=10000,
        description="Managed file digests, including the executable and runtime code objects."
    )


_WINDOWS_NUMPY_CPU_FEATURES: Final[tuple[tuple[str, CpuInstruction], ...]] = (
    ("SSE42", "sse4_2"),
    ("AVX", "avx"),
    ("AVX2", "avx2"),
    ("FMA3", "fma"),
    ("F16C", "f16c"),
    ("BMI2", "bmi2"),
)


def _windows_cpu_features() -> frozenset[str]:
    """Read independent x86-64 CPUID + XGETBV feature flags via NumPy's C detector."""
    try:
        umath = importlib.import_module("numpy._core._multiarray_umath")
    except ImportError:
        return frozenset()
    raw: object = getattr(umath, "__cpu_features__", None)
    if not isinstance(raw, Mapping):
        return frozenset()
    feature_map = cast("Mapping[str, object]", raw)
    return frozenset(
        instruction
        for key, instruction in _WINDOWS_NUMPY_CPU_FEATURES
        if feature_map.get(key) is True
    )


def _host_cpu_features() -> frozenset[str]:
    system = platform.system().lower()
    if system == "windows" and sys.platform == "win32":
        return _windows_cpu_features()
    if system != "linux":
        return frozenset()
    try:
        cpu_info = Path("/proc/cpuinfo").read_text()
    except OSError:
        return frozenset()
    processors = [
        frozenset(value.split())
        for line in cpu_info.splitlines()
        if (parts := line.partition(":"))[0].strip() == "flags"
        and (value := parts[2])
    ]
    return processors[0].intersection(*processors[1:]) if processors else frozenset()


def probe_native_image(binary: Path) -> NativeImageProbe:
    """Verify compiled CPU requirements, source identity and a real GPU device."""
    metadata = binary.parent.parent / "build.json"
    payload_digest: str | None = None
    if metadata.is_file():
        requirements = NativeCpuRequirements.model_validate_json(metadata.read_text())
        if requirements.required_cpu_features and not (
            requirements.required_cpu_features <= _host_cpu_features()
        ):
            raise ValueError("native image engine requires unavailable CPU instructions")
        if requirements.payload_sha256 is not None:
            encoded = json.dumps(requirements.members, sort_keys=True, separators=(",", ":")).encode()
            if not requirements.members or hashlib.sha256(encoded).hexdigest() != requirements.payload_sha256:
                raise ValueError("native image payload manifest identity differs")
            for name, digest in requirements.members.items():
                relative = Path(name)
                if not relative.parts or relative.is_absolute() or ".." in relative.parts or relative.parts[0] != binary.parent.parent.name:
                    raise ValueError("native image payload member is unsafe")
                target = binary.parent.parent.parent / relative
                if not target.is_file() or file_sha256(target) != digest:
                    raise ValueError("native image payload member differs from its identity")
            executable_member = (
                f"{binary.parent.parent.name}/bin/sd-server.exe"
                if binary.suffix.lower() == ".exe"
                else f"{binary.parent.parent.name}/bin/sd-server"
            )
            if requirements.members.get(executable_member) != file_sha256(binary):
                raise ValueError("native image payload does not bind its executable")
            payload_digest = requirements.payload_sha256
    completed = subprocess.run(
        [str(binary), "--skulk-probe"],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
        env=native_image_environment(binary),
    )
    raw = cast("object", json.loads(completed.stdout.strip()))
    if not isinstance(raw, dict):
        raise ValueError("native image probe is not an object")
    record = cast("dict[str, object]", raw)
    binary_digest = file_sha256(binary)
    source_revision = record.get("source_revision")
    if record.get("protocol") != 1 or not isinstance(source_revision, str) or source_revision not in COMPATIBLE_PROBE_SOURCES:
        raise ValueError(
            "native image probe reports an unrecognized protocol or source"
        )
    raw_families = record.get("model_families")
    if raw_families is None:
        families = native_image_source_families(source_revision)
    elif (isinstance(raw_families, list) and 0 < len(cast("list[object]", raw_families)) <= 64
          and all(isinstance(value, str) and re.fullmatch(r"[a-z][a-z0-9_]{0,63}", value)
                  for value in cast("list[object]", raw_families))):
        families = tuple(cast("list[str]", raw_families))
    else:
        raise ValueError("native image probe has invalid implemented model families")
    report = record.get("device_report")
    if not isinstance(report, str):
        raise ValueError("native image probe lacks a device report")
    devices: list[str] = []
    computes: list[ImageCompute] = []
    for line in report.splitlines():
        name = line.split("\t", 1)[0]
        # Vulkan software devices have GPU-like names; their prefix is not hardware proof.
        if any(
            marker in line.lower()
            for marker in (
                "llvmpipe",
                "lavapipe",
                "swiftshader",
                "softpipe",
                "software rasterizer",
            )
        ):
            continue
        prefix = re.sub(r"\d+$", "", name).upper()
        if (compute := _DEVICE_COMPUTES.get(prefix)) is not None:
            devices.append(name)
            if compute not in computes:
                computes.append(compute)
    if not devices:
        raise ValueError("native image engine reports no GPU device")
    return NativeImageProbe(
        source_revision=source_revision,
        model_families=families,
        binary_sha256=binary_digest,
        payload_sha256=payload_digest,
        devices=tuple(devices),
        computes=tuple(computes),
    )


def native_image_environment(binary: Path) -> dict[str, str]:
    """Return an isolated managed-runtime environment without mutating the caller.

    Legacy raw builds retain their operator environment. Managed payloads select
    their verified libraries/code objects while system GPU drivers stay external.
    """
    environment = dict(os.environ)
    metadata = binary.parent.parent / "build.json"
    if not metadata.is_file() or NativeCpuRequirements.model_validate_json(metadata.read_text()).payload_sha256 is None:
        return environment
    libraries = binary.parent.parent / "lib"
    for key in ("LD_PRELOAD", "DYLD_INSERT_LIBRARIES", "DYLD_LIBRARY_PATH", "ROCBLAS_TENSILE_LIBPATH", "HIPBLASLT_TENSILE_LIBPATH"):
        environment.pop(key, None)
    system = platform.system().lower()
    if system == "linux":
        environment["LD_LIBRARY_PATH"] = str(libraries)
    elif system == "windows" and libraries.is_dir():
        existing_path = environment.get("PATH", "")
        environment["PATH"] = (
            f"{libraries}{os.pathsep}{existing_path}" if existing_path else str(libraries)
        )
    for key, component in (("ROCBLAS_TENSILE_LIBPATH", "rocblas"), ("HIPBLASLT_TENSILE_LIBPATH", "hipblaslt")):
        directory = libraries / component / "library"
        if directory.is_dir():
            environment[key] = str(directory)
    return environment


def _cuda_target_matches(target: str, capability: str) -> bool:
    """Apply CUDA cubin/PTX compatibility, including architecture-specific code."""
    device = re.fullmatch(r"(\d+)\.(\d+)", capability)
    compiled = re.fullmatch(r"(\d+)(a?)-(real|virtual)", target)
    if device is None or compiled is None:
        return False
    major, minor = int(device[1]), int(device[2])
    compiled_major, compiled_minor = divmod(int(compiled[1]), 10)
    if compiled[2] == "a":
        return (major, minor) == (compiled_major, compiled_minor)
    if compiled[3] == "virtual":
        return (major, minor) >= (compiled_major, compiled_minor)
    return major == compiled_major and minor >= compiled_minor


def _gpu_requirements_match(
    wheel: StableDiffusionCppWheel, classes: frozenset[str]
) -> bool:
    """Reject a demonstrated compiled-target mismatch, never missing qualification.

    Unknown architecture remains eligible for the bounded native probe/load.
    Vulkan and Metal bind devices through that probe, not GPU marketing names.
    """
    if wheel.compute == "cuda":
        if not any(item == "nvidia" or item.startswith("nvidia:") for item in classes):
            return False
        capabilities = {
            item.removeprefix("nvidia:sm-")
            for item in classes
            if item.startswith("nvidia:sm-")
        }
        known = {item for item in capabilities if re.fullmatch(r"\d+\.\d+", item)}
        return (
            not known
            or not wheel.gpu_targets
            or all(
                any(
                    _cuda_target_matches(target, capability)
                    for target in wheel.gpu_targets
                )
                for capability in known
            )
        )
    if wheel.compute == "rocm":
        if not any(item == "amd" or item.startswith("amd:") for item in classes):
            return False
        targets = {
            item.removeprefix("amd:")
            for item in classes
            if re.fullmatch(r"amd:gfx[0-9a-f]+", item)
        }
        return not targets or not wheel.gpu_targets or targets <= set(wheel.gpu_targets)
    return True


def native_image_build_hardware_matches(
    build: str,
    hardware_classes: frozenset[str],
) -> bool:
    """Check known compiled GPU requirements without using qualification names.

    Unknown operator builds and absent hardware facts defer to the native device
    probe. Published builds reject demonstrated code-object mismatches.
    """
    wheel = _known_wheel_for_build(build)
    return (
        wheel is None
        or not hardware_classes
        or _gpu_requirements_match(wheel, hardware_classes)
    )


def wheel_for_host(
    backend: str, hardware_classes: frozenset[str], *, expected_build: str | None = None
) -> StableDiffusionCppWheel | None:
    """Match host ABI, helper and compiled GPU requirements, not test coverage.

    New placements use the current published default. ``expected_build`` also
    permits an exact retained package for an existing placement; no other older
    package becomes a fallback. Return ``None`` for an incompatible host/build.
    """
    machine = platform.machine().lower()
    system = platform.system().lower()
    machine = (
        {"amd64": "x86_64", "arm64": "aarch64"}.get(machine, machine)
        if system in {"linux", "windows"}
        else machine
    )
    # Manual extraction bypasses pip's compatibility check. Use its standard
    # platform tags so older glibc, musl and older macOS cannot acquire a binary
    # that the host loader cannot start.
    host_platforms = frozenset(platform_tags())
    return next(
        (
            wheel
            for wheel in (
                PUBLISHED_WHEELS if expected_build is None else _known_wheels()
            )
            if (expected_build is None or wheel.build_identity == expected_build)
            and wheel.system == system
            and wheel.architecture == machine
            and wheel.filename.rsplit("-", 1)[1].removesuffix(".whl") in host_platforms
            and backend == f"stable_diffusion_cpp-{wheel.compute}"
            and _gpu_requirements_match(wheel, hardware_classes)
            and (
                not wheel.required_cpu_features
                or wheel.required_cpu_features <= _host_cpu_features()
            )
        ),
        None,
    )


def _root(wheel: StableDiffusionCppWheel) -> Path:
    return SKULK_ENGINES_DIR / "stable_diffusion_cpp" / wheel.source_revision / wheel.sha256


@contextmanager
def _package_lock(root: Path, stop: threading.Event) -> Iterator[None]:
    """Serialize independent worker/doctor processes while allowing cancellation."""
    lock = FileLock(str(root) + ".lock")
    while True:
        if stop.is_set():
            raise ImageEngineInstallError("the preparation", "installation cancelled")
        try:
            lock.acquire(timeout=0.25)
            break
        except FileLockTimeout:
            continue
    try:
        yield
    finally:
        lock.release()


def installable_image_builds(
    facts: NodeFacts, hardware_classes: frozenset[str], *, offline: bool
) -> dict[str, str]:
    """Advertise only published packages an online participating node may acquire."""
    if (
        offline
        or os.environ.get(AUTOPROVISION_OPT_OUT_ENV) == "1"
        or (os.environ.get("SKULK_NODE_PARTICIPATION", "full") != "full")
        or facts.stable_diffusion_cpp_binary.state != "not_configured"
        # No device-visibility selector is qualified yet. Reject ambiguous
        # hosts before offering an install that the native probe must reject.
        or len(facts.gpus) != 1
    ):
        return {}
    builds: dict[str, str] = {}
    for compute in ("metal", "cuda", "rocm", "vulkan"):
        backend = f"stable_diffusion_cpp-{compute}"
        wheel = wheel_for_host(backend, hardware_classes)
        if wheel is not None:
            builds[backend] = wheel.build_identity
    return builds


def rehydrate_native_image(hardware_classes: frozenset[str]) -> Path | None:
    """Wire a verified cached GPU package on restart without downloading."""
    if os.environ.get(BINARY_ENV, "").strip():
        return None
    for compute in ("metal", "cuda", "rocm", "vulkan"):
        wheel = wheel_for_host(f"stable_diffusion_cpp-{compute}", hardware_classes)
        if wheel is None:
            continue
        binary = _verify_payload(_root(wheel), wheel)
        if binary is not None:
            os.environ[BINARY_ENV] = str(binary)
            return binary
    return None


def prepared_native_image(
    backend: str, expected_build: str, hardware_classes: frozenset[str]
) -> Path | None:
    """Resolve a verified installed package for a spawned runner without downloading.

    The runner may have started before its worker installed the engine, so its
    inherited environment cannot prove current cache readiness. Only the exact
    eligible package/build is returned; loading still probes the actual GPU.
    """
    wheel = wheel_for_host(backend, hardware_classes, expected_build=expected_build)
    if wheel is None:
        return None
    return _verify_payload(_root(wheel), wheel)


def _verify_payload(root: Path, wheel: StableDiffusionCppWheel) -> Path | None:
    archive_path = root / wheel.filename
    binary = root / wheel.prefix / wheel.binary_relpath
    if (
        not archive_path.is_file()
        or archive_path.stat().st_size > (wheel.size_bytes or _MAX_PACKAGE_BYTES)
        or (wheel.size_bytes is not None and archive_path.stat().st_size != wheel.size_bytes)
        or file_sha256(archive_path) != wheel.sha256
    ):
        return None
    if (
        not binary.is_file()
        or not os.access(binary, os.X_OK)
        or file_sha256(binary) != wheel.binary_sha256
    ):
        return None
    # Revalidate every extracted runtime file against independently pinned archive bytes.
    with zipfile.ZipFile(archive_path) as archive:
        for item in archive.infolist():
            if not item.filename.startswith(wheel.prefix) or item.is_dir():
                continue
            target = root / item.filename
            if not target.is_file():
                return None
            with archive.open(item) as source:
                digest = hashlib.sha256()
                while chunk := source.read(1024 * 1024):
                    digest.update(chunk)
            if file_sha256(target) != digest.hexdigest():
                return None
    return binary


def install_native_image(
    backend: str,
    expected_build: str,
    hardware_classes: frozenset[str],
    *,
    offline: bool,
    stop: threading.Event,
    environ: Mapping[str, str] | None = None,
) -> Path:
    """Prepare one pinned package, verify actual build/device, then wire the cache.

    Runs off the worker loop. Concurrent requests share a serialized install;
    interruption leaves no final cache. Offline mode only reuses verified bytes.
    """
    env = os.environ if environ is None else environ
    explicit = env.get(BINARY_ENV, "").strip()
    managed_default = explicit and any(
        Path(explicit) == _root(item) / item.prefix / item.binary_relpath
        for item in _known_wheels()
    )
    if explicit and not managed_default:
        binary = Path(explicit)
        observed = probe_native_image(binary)
        if (
            observed.build_identity != expected_build
            or len(observed.devices) != 1
            or backend.removeprefix("stable_diffusion_cpp-") not in observed.computes
        ):
            raise ImageEngineInstallError(
                "the engine check", "override build or GPU differs from placement"
            )
        return binary
    wheel = wheel_for_host(backend, hardware_classes, expected_build=expected_build)
    if wheel is None:
        raise ImageEngineInstallError(
            "the eligibility check",
            "no exact published image engine matches this placement",
        )
    root = _root(wheel)
    root.parent.mkdir(parents=True, exist_ok=True)
    with _INSTALL_LOCK, _package_lock(root, stop):
        if stop.is_set():
            raise ImageEngineInstallError("the preparation", "installation cancelled")
        binary = _verify_payload(root, wheel)
        if binary is None:
            if root.exists():
                raise ImageEngineInstallError(
                    "the integrity check",
                    "cached image engine is corrupt; refusing to replace potentially active files",
                )
            if offline or env.get(AUTOPROVISION_OPT_OUT_ENV) == "1":
                raise ImageEngineInstallError(
                    "the download",
                    "engine is not cached and automatic download is unavailable",
                )
            root.parent.mkdir(parents=True, exist_ok=True)
            package_limit = wheel.size_bytes or _MAX_PACKAGE_BYTES
            expanded_limit = wheel.expanded_size_bytes or _MAX_EXPANDED_BYTES
            if shutil.disk_usage(root.parent).free < package_limit + expanded_limit + 1024**3:
                raise ImageEngineInstallError(
                    "the disk-space check", "insufficient engine staging space"
                )
            with tempfile.TemporaryDirectory(
                prefix=".image-engine-", dir=root.parent
            ) as temporary:
                staging = Path(temporary)
                archive_path = staging / wheel.filename
                digest = hashlib.sha256()
                total = 0
                with (
                    httpx.Client(timeout=httpx.Timeout(60, read=30)) as client,
                    client.stream("GET", wheel.url, follow_redirects=False) as response,
                    archive_path.open("wb") as target,
                ):
                    response.raise_for_status()
                    for chunk in response.iter_bytes(1024 * 1024):
                        if stop.is_set():
                            raise ImageEngineInstallError(
                                "the download", "installation cancelled"
                            )
                        total += len(chunk)
                        if total > package_limit:
                            raise ImageEngineInstallError(
                                "the download",
                                "package exceeds the bounded download size",
                            )
                        digest.update(chunk)
                        target.write(chunk)
                if digest.hexdigest() != wheel.sha256:
                    raise ImageEngineInstallError(
                        "the integrity check", "wheel digest differs from the pin"
                    )
                with zipfile.ZipFile(archive_path) as archive:
                    entries = [
                        item
                        for item in archive.infolist()
                        if item.filename.startswith(wheel.prefix)
                    ]
                    expanded_size = sum(item.file_size for item in entries)
                    if expanded_size > expanded_limit or (wheel.expanded_size_bytes is not None and expanded_size != expanded_limit):
                        raise ImageEngineInstallError(
                            "the integrity check", "expanded package exceeds its bound"
                        )
                    for item in entries:
                        if stop.is_set():
                            raise ImageEngineInstallError(
                                "the extraction", "installation cancelled"
                            )
                        relative = Path(item.filename)
                        if (
                            relative.is_absolute()
                            or ".." in relative.parts
                            or (item.external_attr >> 16) & 0o170000 == 0o120000
                        ):
                            raise ImageEngineInstallError(
                                "the integrity check", "unsafe archive member"
                            )
                        destination = staging / relative
                        if item.is_dir():
                            destination.mkdir(parents=True, exist_ok=True)
                        else:
                            destination.parent.mkdir(parents=True, exist_ok=True)
                            with (
                                archive.open(item) as source,
                                destination.open("wb") as target,
                            ):
                                shutil.copyfileobj(source, target)
                (staging / wheel.prefix / wheel.binary_relpath).chmod(0o755)
                binary = _verify_payload(staging, wheel)
                if binary is None:
                    raise ImageEngineInstallError(
                        "the integrity check",
                        "extracted package differs from its pinned bytes",
                    )
                observed = probe_native_image(binary)
                if (
                    observed.build_identity != expected_build
                    or len(observed.devices) != 1
                    or wheel.compute not in observed.computes
                    or stop.is_set()
                ):
                    raise ImageEngineInstallError(
                        "the engine check",
                        "prepared binary cannot serve the selected GPU",
                    )
                staging.rename(root)
                binary = root / wheel.prefix / wheel.binary_relpath
        observed = probe_native_image(binary)
        if (
            observed.build_identity != expected_build
            or len(observed.devices) != 1
            or wheel.compute not in observed.computes
        ):
            raise ImageEngineInstallError(
                "the engine check", "cached build/device no longer matches placement"
            )
        # Old stamped instances may coexist with the default build. Preparing
        # their exact cache must not change what new placements advertise.
        if wheel in PUBLISHED_WHEELS:
            os.environ[BINARY_ENV] = str(binary)
        return binary
