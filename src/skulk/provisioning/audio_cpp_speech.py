"""Install the pinned audio.cpp speech server for a node that serves speech.

Speech on Linux AMD and NVIDIA nodes runs through an ``audiocpp_server`` built
from one audio.cpp revision with Skulk's speech model families. It is a
separate package and a separate pin from the audio.cpp music engine
(:mod:`skulk.provisioning.audio_cpp`): the two are built from different
revisions, are cached apart, and never replace each other.

A node gets the server in one of two ways. An operator names an executable
with ``SKULK_AUDIO_CPP_SPEECH_BIN`` (or the ``_VULKAN_BIN`` / ``_CUDA_BIN``
form for one compute lane), or the node installs the wheel pinned here for its
platform. Either way the executable must report the pinned source revision,
and the model specs beside it must have the pinned digests, before node facts
advertise a speech lane.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import sys
import tempfile
import threading
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import Final, Literal, cast, final

import httpx
from packaging.tags import platform_tags
from pydantic import BaseModel, ConfigDict, Field

from skulk.provisioning.llama_server import (
    AUTOPROVISION_OPT_OUT_ENV,
    user_cuda_runtime_library_dirs,
)
from skulk.shared.backends import (
    AUDIO_CPP_SPEECH_BIN_ENV,
    AUDIO_CPP_SPEECH_BUILD_LABEL,
    AUDIO_CPP_SPEECH_CUDA_BIN_ENV,
    AUDIO_CPP_SPEECH_SPECS_DIR_ENV,
    AUDIO_CPP_SPEECH_VULKAN_BIN_ENV,
)
from skulk.shared.constants import SKULK_ENGINES_DIR
from skulk.shared.types.node_facts import NodeFacts

AUDIO_CPP_SPEECH_SOURCE_REVISION: Final = "b913f2e4cfc731eb97712af5545d80f3dbd68cad"
"""Exact audio.cpp commit (release v0.9.7) the speech server is built from."""

AUDIO_CPP_SPEECH_SOURCE_RELEASE: Final = "v0.9.7"

AUDIO_CPP_SPEECH_FAMILIES: Final[tuple[str, ...]] = (
    "qwen3_tts",
    "fish_audio",
    "parakeet_tdt",
    "canary_asr",
    "voxtral_realtime",
)
"""Model families compiled into the packaged server. A card whose family is
not listed cannot be loaded by it."""

AUDIO_CPP_SPEECH_MODEL_SPEC_SHA256: Final[dict[str, str]] = {
    "qwen3_tts.json": "c3911736c67b2358bfef2bbf83de336b6790c36e06c679ae70625b872912fb75",
    "fish_audio.json": "4008dae241bf789553be1991df325138c86f387a5bd1c12ed91b626c37cab3d7",
    "parakeet_tdt.json": "a243264105cabd03a99ddc44b29e474a596d81e2735741ffd15a7f0ff0a3c6d1",
    "canary_asr.json": "c91fdc69297e8b7611115f03455558fbdad862c4ff16ba2fa452efbe68883a46",
    "voxtral_realtime.json": "f358da53937263c7e6aa2005b5f32577b314a2f05b5c636eaf15f8cfc81ef6e2",
}
"""SHA-256 of each family's model spec at the pinned commit."""

AudioCppSpeechVariant = Literal["cpu", "vulkan", "cuda"]
AUDIO_CPP_SPEECH_VARIANTS: Final[tuple[AudioCppSpeechVariant, ...]] = (
    "cpu",
    "vulkan",
    "cuda",
)

_MAX_WHEEL_BYTES: Final = 1024 * 1024 * 1024
_MAX_EXPANDED_BYTES: Final = 2 * 1024 * 1024 * 1024
_LICENSES: Final[tuple[str, ...]] = (
    "AUDIO_CPP_LICENSE.txt",
    "THIRD_PARTY_NOTICES.txt",
)
_INSTALL_LOCK = threading.Lock()


@final
class AudioCppSpeechWheel(BaseModel):
    """One immutable speech engine wheel for one platform and compute lane."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    filename: str = Field(
    pattern=(
        r"^skulk_audio_cpp_speech_(?:cpu|vulkan|cuda)-0\.9\.7\.post[0-9]+-"
        r"py3-none-(?:manylinux_2_35_(?:x86_64|aarch64)|win_amd64)\.whl$"
    )
    )
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    binary_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    """SHA-256 of the packaged executable: the build a node reports once the
    wheel is installed, known here so a placement can name it beforehand."""
    cuda_targets: frozenset[str] = frozenset()
    """GPU generations a CUDA wheel carries code for, as hardware classes such
    as ``nvidia:sm-12.1``. Empty for CPU and Vulkan wheels."""

    @property
    def url(self) -> str:
        """Return the immutable wheel URL; the installer verifies its digest."""
        return "https://wheels.foxlight.ai/wheels/" + self.filename

    @property
    def build_identity(self) -> str:
        """Return the build identity a node reports for this wheel's server."""
        return f"{AUDIO_CPP_SPEECH_BUILD_LABEL}@sha256:{self.binary_sha256}"

    @property
    def variant(self) -> AudioCppSpeechVariant:
        """Return the compute lane the filename names."""
        for variant in AUDIO_CPP_SPEECH_VARIANTS:
            if self.filename.startswith(f"skulk_audio_cpp_speech_{variant}-"):
                return variant
        raise ValueError(f"unknown speech wheel variant: {self.filename}")

    @property
    def package_prefix(self) -> str:
        """Return the wheel's package directory, with a trailing slash."""
        return f"skulk_audio_cpp_speech_{self.variant}/"

    @property
    def platform_tag(self) -> str:
        """Return the wheel's platform tag, such as ``manylinux_2_35_x86_64``."""
        return self.filename.rsplit("-", 1)[1].removesuffix(".whl")

    @property
    def binary_relpath(self) -> str:
        """Return the archive-relative executable path inside the package."""
        return (
            "bin/audiocpp_server.exe"
            if self.platform_tag == "win_amd64"
            else "bin/audiocpp_server"
        )


# Published wheels by (variant, system, machine). A wheel is listed here only
# after its exact bytes loaded and ran the speech models on the hardware it is
# built for. A platform with no entry installs nothing on demand; an operator
# can still name an executable with the environment variables above.
AUDIO_CPP_SPEECH_WHEELS: Final[
    dict[tuple[AudioCppSpeechVariant, str, str], AudioCppSpeechWheel]
] = {
    ("cpu", "linux", "x86_64"): AudioCppSpeechWheel(
        filename=(
            "skulk_audio_cpp_speech_cpu-0.9.7.post1-py3-none-manylinux_2_35_x86_64.whl"
        ),
        sha256="9aa1b1ecda22a1081e971fce840551b2f05e48ce5dde174b8746676a9e6316e5",
        binary_sha256=(
            "a90f131156f2223060fc2913b7d2e8c285d854640ebb1caedef93620bc6e3fa8"
        ),
    ),
    ("cpu", "linux", "aarch64"): AudioCppSpeechWheel(
        filename=(
            "skulk_audio_cpp_speech_cpu-0.9.7.post1-py3-none-manylinux_2_35_aarch64.whl"
        ),
        sha256="7346477e3134c48ef24ccf18f0f12f3b1b3b81a8d2e864273649ce50bf21a674",
        binary_sha256=(
            "928096c6d57fbfd21d9738a87b5c675cdd793d3597fffef31c44cdf691dae5f1"
        ),
    ),
    ("vulkan", "linux", "x86_64"): AudioCppSpeechWheel(
        filename=(
            "skulk_audio_cpp_speech_vulkan-0.9.7.post1-py3-none-manylinux_2_35_x86_64.whl"
        ),
        sha256="ac7b05d3d1088b913d923ca10ee470686ab262a0f50b91d8fe19b34153d1a399",
        binary_sha256=(
            "36efb8ddf8f676c611808753437f5dfc721544cc833257606dc1ddf1ac396e72"
        ),
    ),
    # Compiled for compute capabilities 7.5, 8.0, 8.6, 8.9 and 12.0. A GPU of
    # another generation (9.0, 10.0) has no code in this wheel.
    ("cuda", "linux", "x86_64"): AudioCppSpeechWheel(
        filename=(
            "skulk_audio_cpp_speech_cuda-0.9.7.post1-py3-none-manylinux_2_35_x86_64.whl"
        ),
        sha256="4236fb3541fc8c952c69430dce0da98d300924188c5480523f3726313efaadb1",
        binary_sha256=(
            "693176a3adec6584cbba7346fc8127c1fd8c97ba990a22b2013cb595b7988098"
        ),
        cuda_targets=frozenset(
            {
                "nvidia:sm-7.5",
                "nvidia:sm-8.0",
                "nvidia:sm-8.6",
                "nvidia:sm-8.9",
                "nvidia:sm-12.0",
            }
        ),
    ),
    # Compiled for compute capability 12.1 only (Grace Blackwell, GB10).
    ("cuda", "linux", "aarch64"): AudioCppSpeechWheel(
        filename=(
            "skulk_audio_cpp_speech_cuda-0.9.7.post1-py3-none-manylinux_2_35_aarch64.whl"
        ),
        sha256="27f93c5499925dd260210df756687aab29fc1f42c08921f02818454ecc876808",
        binary_sha256=(
            "41deea3dfe4e10fe485144b6528594af0023e84d2d577f4259ea94ea568cb590"
        ),
        cuda_targets=frozenset({"nvidia:sm-12.1"}),
    ),
    ("cpu", "win32", "x86_64"): AudioCppSpeechWheel(
        filename="skulk_audio_cpp_speech_cpu-0.9.7.post1-py3-none-win_amd64.whl",
        sha256="48b21bb1bdb34c4bc0e467ef93aa87a4d93ad515a5a7f438ad70c8bca288fb4e",
        binary_sha256=(
            "a65001d7a49e342f932b588359a8e1617ced600ad755194e4e351f85de233a7c"
        ),
    ),
    ("vulkan", "win32", "x86_64"): AudioCppSpeechWheel(
        filename="skulk_audio_cpp_speech_vulkan-0.9.7.post1-py3-none-win_amd64.whl",
        sha256="7fd33eccb1395214a4ec1c80735eafff0ffdb5b7141d80cfc9ba9609b33274db",
        binary_sha256=(
            "2830e68da41238cd74f9dece8983b7f9de102b4f66f88e202128921cd0ed6ee0"
        ),
    ),
    ("cuda", "win32", "x86_64"): AudioCppSpeechWheel(
        filename="skulk_audio_cpp_speech_cuda-0.9.7.post1-py3-none-win_amd64.whl",
        sha256="78b6786dd0b32b3dd7ab4bd39ef212af38cfcc34c1e0eb0d643c4f7d1b682874",
        binary_sha256=(
            "cceb13ee09d6d4bcd7078cf735885f0440fa57b634bf93c4ed63ab00ec4b81ab"
        ),
        cuda_targets=frozenset(
            {
                "nvidia:sm-7.5",
                "nvidia:sm-8.0",
                "nvidia:sm-8.6",
                "nvidia:sm-8.9",
                "nvidia:sm-12.0",
            }
        ),
    ),
}


def _host_target(system: str | None, machine: str | None) -> tuple[str, str]:
    """Normalize this host's operating system and CPU architecture."""
    normalized = (machine or platform.machine()).lower()
    return (
        system or sys.platform,
        {"amd64": "x86_64", "arm64": "aarch64"}.get(normalized, normalized),
    )


def audio_cpp_speech_wheel_for_host(
    variant: AudioCppSpeechVariant,
    *,
    system: str | None = None,
    machine: str | None = None,
) -> AudioCppSpeechWheel | None:
    """Return the published wheel for one compute lane on this host, if any.

    A wheel is returned only when this host's loader can run it. Skulk
    unpacks the wheel itself, so an installer's platform check never runs;
    the same standard platform tags are consulted here, and a host with an
    older glibc, or with musl, is offered nothing.
    """
    target_system, target_machine = _host_target(system, machine)
    wheel = AUDIO_CPP_SPEECH_WHEELS.get((variant, target_system, target_machine))
    if wheel is None or wheel.platform_tag not in frozenset(platform_tags()):
        return None
    return wheel


def installable_audio_cpp_speech_builds(
    facts: NodeFacts,
    hardware_classes: frozenset[str],
    *,
    environ: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Return the speech lanes this host could install, by backend tag.

    A lane is offered when a wheel is published for this host, no server is
    configured for that variant, and the hardware it drives is present: any
    AMD or Intel GPU for Vulkan, and for CUDA exactly one NVIDIA GPU of a
    generation the wheel carries code for. A node that installs nothing by
    policy (auto-provisioning off, or not a full participant) is offered
    nothing.

    Args:
        facts: This host's observed facts.
        hardware_classes: This host's hardware classes, as the inventory
            reports them (for example ``nvidia:sm-12.1``).
        environ: Environment to read policy from; the process environment
            when omitted.
    """
    env = os.environ if environ is None else environ
    if (
        env.get(AUTOPROVISION_OPT_OUT_ENV) == "1"
        or env.get("SKULK_NODE_PARTICIPATION", "full").strip().lower() != "full"
    ):
        return {}
    configured = {lane.variant for lane in facts.audio_cpp_speech_lanes}
    builds: dict[str, str] = {}
    for variant in AUDIO_CPP_SPEECH_VARIANTS:
        wheel = audio_cpp_speech_wheel_for_host(variant, system=facts.platform)
        if wheel is None or variant in configured:
            continue
        if variant == "vulkan" and not (facts.gpus_of("amd") or facts.gpus_of("intel")):
            continue
        if variant == "cuda" and (
            len(facts.gpus_of("nvidia")) != 1
            or not (wheel.cuda_targets & hardware_classes)
        ):
            continue
        builds[f"audio_cpp_speech-{variant}"] = wheel.build_identity
    return builds


def bin_env_var_for_variant(variant: AudioCppSpeechVariant) -> str:
    """Return the environment variable that names one lane's executable."""
    return {
        "cpu": AUDIO_CPP_SPEECH_BIN_ENV,
        "vulkan": AUDIO_CPP_SPEECH_VULKAN_BIN_ENV,
        "cuda": AUDIO_CPP_SPEECH_CUDA_BIN_ENV,
    }[variant]


def _is_executable_server(path: Path) -> bool:
    """Return whether ``path`` is an executable server file on this platform."""
    if not path.is_file():
        return False
    if sys.platform == "win32":
        return path.suffix.lower() in {".exe", ".cmd", ".bat"}
    return os.access(path, os.X_OK)


def required_members(wheel: AudioCppSpeechWheel) -> frozenset[str]:
    """Return the archive members a speech wheel must contain."""
    prefix = wheel.package_prefix
    return frozenset(
        {
            prefix + wheel.binary_relpath,
            *(prefix + "model_specs/" + name for name in AUDIO_CPP_SPEECH_MODEL_SPEC_SHA256),
            *(prefix + "licenses/" + name for name in _LICENSES),
        }
    )


def speech_server_environment(
    environ: Mapping[str, str] | None = None,
    *,
    binary: Path | None = None,
) -> dict[str, str]:
    """Return the environment a speech server is probed and launched with.

    The CUDA build links the CUDA runtime, cuBLAS and NCCL, which are toolkit
    libraries, not part of the NVIDIA driver. A host that has the toolkit
    finds them on its own loader path. A driver-only host usually still has
    them from Skulk's packaged wheel ``lib`` directory or CUDA llama.cpp
    engine, whose NVIDIA packages put them under ``nvidia/<package>/lib`` (or
    ``bin`` on Windows): inside Skulk's Python environment, or, when that
    environment is read-only, in the copy of that engine installed for the
    user. Bundled wheel libraries are prepended on Windows; fallback NVIDIA
    package directories are appended after anything the operator set.
    """
    env = dict(os.environ if environ is None else environ)
    if sys.platform == "win32":
        prepended: list[str] = []
        if binary is not None:
            lib_dir = binary.parent.parent / "lib"
            if lib_dir.is_dir():
                prepended.append(str(lib_dir))
        appended: list[str] = []
        for root in sys.path:
            packages = Path(root) / "nvidia"
            if not root or not packages.is_dir():
                continue
            appended += [
                str(library)
                for library in sorted(packages.glob("*/bin"))
                if library.is_dir()
            ]
        appended += [str(library) for library in user_cuda_runtime_library_dirs()]
        if prepended or appended:
            existing = [*filter(None, env.get("PATH", "").split(";"))]
            env["PATH"] = ";".join(
                dict.fromkeys([*prepended, *existing, *appended])
            )
        return env
    if sys.platform != "linux":
        return env
    directories: list[str] = []
    for root in sys.path:
        packages = Path(root) / "nvidia"
        if not root or not packages.is_dir():
            continue
        directories += [
            str(library)
            for library in sorted(packages.glob("*/lib"))
            if library.is_dir()
        ]
    directories += [str(library) for library in user_cuda_runtime_library_dirs()]
    if directories:
        existing = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = os.pathsep.join(
            [*filter(None, existing.split(os.pathsep)), *dict.fromkeys(directories)]
        )
    return env


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _cache_root(wheel: AudioCppSpeechWheel) -> Path:
    # Keyed by full wheel SHA-256 directly under audio_cpp_speech/ (omitting a
    # redundant 40-char git SHA directory) so every extracted path stays well
    # under Windows' default 259-char MAX_PATH when LongPathsEnabled is 0.
    return SKULK_ENGINES_DIR / "audio_cpp_speech" / wheel.sha256


def _cached_binary(root: Path, wheel: AudioCppSpeechWheel) -> Path | None:
    """Return the cached executable when every cached file matches the wheel.

    The record beside the payload is not trusted by itself: the retained wheel
    is hashed against the pin, and each extracted file is compared with the
    archive member it came from.
    """
    prefix = wheel.package_prefix
    binary = root / prefix / wheel.binary_relpath
    wheel_path = root / wheel.filename
    try:
        raw = cast("object", json.loads((root / "provisioned.json").read_text()))
        if not isinstance(raw, dict):
            return None
        record = cast("dict[str, object]", raw)
        if (
            record.get("source_revision") != AUDIO_CPP_SPEECH_SOURCE_REVISION
            or record.get("wheel_sha256") != wheel.sha256
            or not wheel_path.is_file()
            or wheel_path.stat().st_size > _MAX_WHEEL_BYTES
            or _sha256(wheel_path) != wheel.sha256
        ):
            return None
        if not _is_executable_server(binary):
            return None
        member_hashes = record.get("member_sha256")
        if not isinstance(member_hashes, dict):
            return None
        hashes = cast("dict[str, object]", member_hashes)
        with zipfile.ZipFile(wheel_path) as archive:
            members = {item.filename: item for item in archive.infolist()}
            checked = required_members(wheel) | {
                name
                for name, item in members.items()
                if name.startswith(f"{prefix}lib/") and not item.is_dir()
            }
            if not members.keys() >= checked or sum(
                members[member].file_size for member in checked
            ) > _MAX_EXPANDED_BYTES:
                return None
            for member in checked:
                expected = hashes.get(member)
                path = root / member
                if not isinstance(expected, str) or not path.is_file():
                    return None
                archive_digest = hashlib.sha256()
                with archive.open(members[member]) as stream:
                    while chunk := stream.read(1024 * 1024):
                        archive_digest.update(chunk)
                if expected != archive_digest.hexdigest() or _sha256(path) != expected:
                    return None
    except (OSError, ValueError, KeyError, zipfile.BadZipFile):
        return None
    return binary


def is_managed_audio_cpp_speech_path(binary: Path) -> bool:
    """Whether a path lies in Skulk's own cache of speech engine packages.

    Such a path was put there by an install and is trusted only after its
    whole payload has been checked against the pinned wheel. Any other path
    is an operator's own server, which the operator vouches for.
    """
    cache = SKULK_ENGINES_DIR / "audio_cpp_speech"
    try:
        return binary.resolve().is_relative_to(cache.resolve())
    except OSError:
        return False


def verified_cached_audio_cpp_speech_binary(binary: Path) -> bool:
    """Return whether this executable is this host's verified cached package."""
    for variant in AUDIO_CPP_SPEECH_VARIANTS:
        wheel = audio_cpp_speech_wheel_for_host(variant)
        if wheel is None:
            continue
        root = _cache_root(wheel)
        if (
            binary == root / wheel.package_prefix / wheel.binary_relpath
            and _cached_binary(root, wheel) == binary
        ):
            return True
    return False


def audio_cpp_speech_model_specs(
    binary: Path, *, environ: Mapping[str, str] | None = None
) -> Path:
    """Return the directory of pinned model specs for one executable.

    Args:
        binary: Absolute path of the speech server.
        environ: Environment to read the specs override from; the process
            environment when omitted.

    Returns:
        ``SKULK_AUDIO_CPP_SPEECH_SPECS_DIR`` when set, otherwise the
        ``model_specs`` directory beside the executable's ``bin`` directory.

    Raises:
        RuntimeError: A path is relative, or a spec is missing or differs from
            the pinned digest.
    """
    env = os.environ if environ is None else environ
    configured = env.get(AUDIO_CPP_SPEECH_SPECS_DIR_ENV, "").strip()
    directory = Path(configured) if configured else binary.parent.parent / "model_specs"
    if not binary.is_absolute() or not directory.is_absolute():
        raise RuntimeError(
            "audio.cpp speech binary and model specs paths must be absolute"
        )
    for name, expected_digest in AUDIO_CPP_SPEECH_MODEL_SPEC_SHA256.items():
        path = directory / name
        if not path.is_file() or _sha256(path) != expected_digest:
            raise RuntimeError(
                f"audio.cpp speech model spec {name} is missing or differs from "
                f"the pin in {directory}; set {AUDIO_CPP_SPEECH_SPECS_DIR_ENV} to "
                f"the {AUDIO_CPP_SPEECH_SOURCE_RELEASE} model_specs directory"
            )
    return directory


def rehydrate_cached_audio_cpp_speech(
    *, environ: Mapping[str, str] | None = None
) -> Path | None:
    """Wire already verified cached packages at startup, without any download.

    A lane an operator named explicitly is left alone. Returns the first
    cached executable that was wired, or ``None``.
    """
    env = os.environ if environ is None else environ
    selected: Path | None = None
    for variant in AUDIO_CPP_SPEECH_VARIANTS:
        variable = bin_env_var_for_variant(variant)
        if env.get(variable, "").strip():
            continue
        wheel = audio_cpp_speech_wheel_for_host(variant)
        if wheel is None:
            continue
        try:
            cached = _cached_binary(_cache_root(wheel), wheel)
        except OSError:
            continue
        if cached is not None:
            os.environ[variable] = str(cached)
            if selected is None:
                selected = cached
    return selected


def _download_wheel(wheel: AudioCppSpeechWheel, destination: Path) -> None:
    """Stream a bounded wheel from the engine channel and verify SHA-256."""
    total = 0
    digest = hashlib.sha256()
    with (
        httpx.Client(timeout=httpx.Timeout(60.0, read=300.0)) as client,
        client.stream("GET", wheel.url, follow_redirects=False) as response,
        destination.open("wb") as stream,
    ):
        response.raise_for_status()
        for chunk in response.iter_bytes(1024 * 1024):
            total += len(chunk)
            if total > _MAX_WHEEL_BYTES:
                raise RuntimeError(
                    "audio.cpp speech engine package exceeds the download limit"
                )
            digest.update(chunk)
            stream.write(chunk)
    if digest.hexdigest() != wheel.sha256:
        raise RuntimeError("audio.cpp speech engine package SHA-256 differs from the pin")


def _extract_wheel(
    wheel: AudioCppSpeechWheel, wheel_path: Path, staging: Path
) -> tuple[str, dict[str, str]]:
    """Extract only the fixed runtime payload from a verified wheel."""
    required = required_members(wheel)
    prefix = wheel.package_prefix
    with zipfile.ZipFile(wheel_path) as archive:
        members = {item.filename: item for item in archive.infolist()}
        if not members.keys() >= required:
            raise RuntimeError(
                "audio.cpp speech engine package lacks required runtime files"
            )
        wanted = {
            name: item
            for name, item in members.items()
            if name in required
            or (name.startswith(f"{prefix}lib/") and not item.is_dir())
            or (name.startswith(f"{prefix}licenses/") and not item.is_dir())
        }
        if sum(item.file_size for item in wanted.values()) > _MAX_EXPANDED_BYTES:
            raise RuntimeError("audio.cpp speech engine package expands beyond its limit")
        for name, item in wanted.items():
            relative = Path(name)
            if relative.is_absolute() or ".." in relative.parts:
                raise RuntimeError(
                    "audio.cpp speech engine package contains an unsafe path"
                )
            target = staging / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(item) as source, target.open("wb") as destination:
                shutil.copyfileobj(source, destination, length=1024 * 1024)
    binary = staging / prefix / wheel.binary_relpath
    if sys.platform != "win32":
        binary.chmod(0o755)
    return _sha256(binary), {name: _sha256(staging / name) for name in sorted(wanted)}


def prepare_audio_cpp_speech(
    *,
    variant: AudioCppSpeechVariant,
    environ: Mapping[str, str] | None = None,
) -> Path:
    """Return a usable speech server for one compute lane, installing if needed.

    An executable an operator named for the lane is checked and returned. With
    none named, an intact cached package is used without contacting the wheel
    index; otherwise the wheel pinned for this host is downloaded, verified
    and extracted. Runs in a worker thread: it blocks on disk and network.

    Raises:
        RuntimeError: The named executable is unusable, no wheel is published
            for this host and lane, installing is switched off, or a downloaded
            or cached package fails verification.
    """
    env = os.environ if environ is None else environ
    variable = bin_env_var_for_variant(variant)
    explicit = env.get(variable, "").strip()
    # After an install or a restart the variable names Skulk's own cache. That
    # is not an operator's server: it goes through full verification below,
    # which reinstalls it if any cached file has changed.
    if explicit and not is_managed_audio_cpp_speech_path(Path(explicit)):
        path = Path(explicit)
        if not _is_executable_server(path):
            raise RuntimeError(
                f"{variable} names no executable audio.cpp speech server: {explicit}"
            )
        audio_cpp_speech_model_specs(path, environ=env)
        return path
    wheel = audio_cpp_speech_wheel_for_host(variant)
    if wheel is None:
        system, machine = _host_target(None, None)
        raise RuntimeError(
            "No SHA-256-pinned audio.cpp speech engine package has been published "
            f"for {variant} on {system}/{machine}; set {variable} to a server built "
            f"from audio.cpp {AUDIO_CPP_SPEECH_SOURCE_RELEASE}"
        )
    with _INSTALL_LOCK:
        return _prepare_pinned(wheel, env=env)


class AudioCppSpeechInstallError(RuntimeError):
    """One on-demand speech engine install failed, at a named step."""

    def __init__(self, step: str, detail: str) -> None:
        """Keep the step for operator guidance and the detail for the log."""
        super().__init__(f"{step}: {detail}")
        self.step = step
        self.detail = detail


def install_audio_cpp_speech_on_demand(
    resolved_backend: str | None, expected_build: str | None
) -> Path:
    """Install the speech server a placement named, and return its executable.

    The placement names a compute lane and the exact build it expects. The
    wheel published for this host and lane must be that build; anything else
    means the placement was made against a different release of Skulk, and
    installing a different server under its name would be wrong.

    Raises:
        AudioCppSpeechInstallError: The placement is incomplete, no matching
            wheel is published for this host, or the install failed.
    """
    variant: AudioCppSpeechVariant | None = None
    for candidate in AUDIO_CPP_SPEECH_VARIANTS:
        if resolved_backend == f"audio_cpp_speech-{candidate}":
            variant = candidate
    if variant is None or expected_build is None:
        raise AudioCppSpeechInstallError(
            "the placement check",
            "speech placement lacks its compute lane or exact engine build",
        )
    wheel = audio_cpp_speech_wheel_for_host(variant)
    if wheel is None or wheel.build_identity != expected_build:
        raise AudioCppSpeechInstallError(
            "the placement check",
            f"no published {variant} speech engine package for this host is the "
            "build the placement named",
        )
    try:
        return prepare_audio_cpp_speech(variant=variant)
    except httpx.HTTPError as error:
        raise AudioCppSpeechInstallError("the download", str(error)) from error
    except (OSError, RuntimeError, zipfile.BadZipFile) as error:
        raise AudioCppSpeechInstallError("the install", str(error)) from error


def _prepare_pinned(wheel: AudioCppSpeechWheel, *, env: Mapping[str, str]) -> Path:
    """Verify the cache or install the wheel; one install at a time per process."""
    variable = bin_env_var_for_variant(wheel.variant)
    root = _cache_root(wheel)
    cached = _cached_binary(root, wheel)
    if cached is not None:
        os.environ[variable] = str(cached)
        return cached
    if env.get(AUTOPROVISION_OPT_OUT_ENV) == "1":
        raise RuntimeError(
            "the audio.cpp speech engine is not in the verified local cache and "
            "engine auto-provisioning is disabled"
        )
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="audio-cpp-speech-", dir=root.parent
    ) as temporary:
        staging = Path(temporary)
        wheel_path = staging / wheel.filename
        _download_wheel(wheel, wheel_path)
        binary_sha256, member_sha256 = _extract_wheel(wheel, wheel_path, staging)
        # Offline revalidation needs the original pinned bytes: a record beside
        # the payload cannot establish integrity by itself.
        (staging / "provisioned.json").write_text(
            json.dumps(
                {
                    "source_revision": AUDIO_CPP_SPEECH_SOURCE_REVISION,
                    "wheel_sha256": wheel.sha256,
                    "binary_sha256": binary_sha256,
                    "member_sha256": member_sha256,
                }
            )
        )
        if root.exists():
            shutil.rmtree(root)
        staging.rename(root)
    cached = _cached_binary(root, wheel)
    if cached is None:
        raise RuntimeError(
            "audio.cpp speech engine package failed post-install verification"
        )
    os.environ[variable] = str(cached)
    return cached
