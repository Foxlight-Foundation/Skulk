"""Backend capability tags: the shared vocabulary for engine + compute routing.

A *backend tag* names how a model is actually executed on a node, in the form
``<engine>-<compute>`` (for example ``mlx-metal``, ``llama_cpp-vulkan``,
``llama_cpp-rocm``). Two axes are deliberately folded into one self-describing
string:

- **engine** -- which inference runtime loads and runs the model (``mlx`` vs
  ``llama_cpp``). This is what selects the worker runner class.
- **compute** -- which compute backend that runtime drives on a given node
  (Apple ``metal``; for llama.cpp ``vulkan`` / ``rocm`` / ``cuda`` / ``cpu``).
  The *same* model file runs identically across compute backends, but their
  performance differs per model, so a card may prefer one (see
  ``PlacementCardConfig.backend_preference``).

Nodes advertise the set of tags they can actually serve (probed +
operator-declared) in ``NodeResources.backends``; cards declare the set they are
*allowed* on (``compatible_backends``, a hard placement filter) and an ordered
*preference* among them (soft, with graceful fallback). Keeping the filter and
the preference separate is what lets a model say "fastest on Vulkan, but ROCm is
fine" and still place on a ROCm-only node.

For backward compatibility a node also advertises the bare engine tag alongside
each compound tag (a Mac advertises both ``mlx`` and ``mlx-metal``), so cards
written against the original ``{"mlx"}`` vocabulary keep matching unchanged.
"""

from __future__ import annotations

import os
import re
import sys
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import AbstractSet, Final, Literal

from loguru import logger

_WINDOWS_EXECUTABLE_SUFFIXES: Final = (".exe", ".cmd", ".bat", ".com")


def _is_executable_file(path: str, *, platform_name: str | None = None) -> bool:
    """Whether ``path`` names an existing executable file on ``platform_name``."""
    if not os.path.isfile(path):
        return False
    effective = platform_name or sys.platform
    if effective == "win32":
        return Path(path).suffix.lower() in _WINDOWS_EXECUTABLE_SUFFIXES
    if os.name == "nt":
        return True
    return os.access(path, os.X_OK)


EngineType = Literal[
    "mlx",
    "mlx_audio",
    "llama_cpp",
    "llama_server",
    "vllm",
    "test_video",
    "comfy",
    "audio_cpp",
    "audio_cpp_speech",
    "ace_step",
    "demucs",
    "stable_diffusion_cpp",
    "mlx_video",
]
"""Inference runtime that loads and runs a model; selects the worker runner.

``llama_server`` is a *served-backend* engine: instead of loading the model
in-process (like ``mlx`` and ``llama_cpp``), the worker launches an external
``llama-server`` subprocess and proxies its OpenAI HTTP API. It is the only way
to reach llama.cpp's native multi-token-prediction speculative decoding
(``--spec-type draft-mtp``), whose orchestration lives in the server application
rather than ``libllama`` / the Python binding. It coexists with the in-process
``llama_cpp`` engine and is selected per model by the card's ``compatible_backends``.

``vllm`` is a second served-backend engine (same managed-subprocess-plus-proxy
shape as ``llama_server``): the worker launches an external ``vllm serve`` process
and proxies its OpenAI HTTP API. It is the GPU-serving fast path -- vLLM's
continuous batching and paged attention hold latency flat and grow aggregate
throughput under concurrent load where the single-stream engines collapse (a
benchmark on an A100 measured llama.cpp's time-to-first-token hitting ~31s at
64-way concurrency vs vLLM's ~0.5s). It coexists with ``llama_cpp`` /
``llama_server``: the planner picks by hardware and expected concurrency, since
vLLM's win is concurrency, not single-stream (on GPUs without native FP4 the
in-process engines can beat it for one request). GPU-only in scope: ``cuda``
(NVIDIA) and ``rocm`` (AMD CDNA).

``mlx_audio`` is the single-node speech engine backed by the upstream
``mlx-audio`` package. It is kept separate from ``mlx`` because TTS/STT model
loading, generation, and future realtime session contracts are not the same as
the text/vision MLX runner.

``test_video`` is the deterministic test video engine: it renders synthetic
audio-video clips in-process so the video substrate can be exercised end to
end without a GPU. A node advertises it only when ``SKULK_TEST_VIDEO_ENGINE``
is set, and it serves only the bundled ``foxlight/test-video`` card.

``comfy`` is the served audio-video engine: the worker launches a pinned
ComfyUI checkout headless from its own managed virtual environment and
drives it over its HTTP API with the graph templates a video card declares.
GPU-only (``cuda`` today, ``rocm`` once the Strix lane is qualified). The
node provisions the pinned checkout and torch wheel set on demand when
video models are enabled, or an operator points ``SKULK_COMFY_BIN`` and
``SKULK_COMFY_ROOT`` at an existing install.

``audio_cpp_speech`` is the served speech engine for nodes without
``mlx_audio``: the worker launches an ``audiocpp_server`` built from a pinned
audio.cpp revision with Skulk's speech model families and proxies its speech
and transcription HTTP API. It is a different engine from ``audio_cpp``, the
music engine, the way ``mlx_audio`` is a different engine from ``mlx``: the
two are separate pinned builds with separate packages, so advancing one never
changes the bytes the other runs.
"""

ComputeBackend = Literal["metal", "vulkan", "rocm", "cuda", "cpu"]
"""Compute backend a runtime drives on a node."""

# Explicit typed tuples (rather than typing.get_args, which erases to Any) so the
# values stay narrowed to their Literal types where they are consumed.
_ENGINES: Final[tuple[EngineType, ...]] = (
    "mlx",
    "mlx_audio",
    "llama_cpp",
    "llama_server",
    "vllm",
    "test_video",
    "comfy",
    "audio_cpp",
    "audio_cpp_speech",
    "ace_step",
    "demucs",
    "stable_diffusion_cpp",
    "mlx_video",
)
_COMPUTE_BACKENDS: Final[tuple[ComputeBackend, ...]] = (
    "metal",
    "vulkan",
    "rocm",
    "cuda",
    "cpu",
)

_TAG_SEPARATOR: Final = "-"

# Operator declaration of which llama.cpp compute backends a node was built with,
# as a comma-separated list (e.g. "vulkan" or "vulkan,rocm"). The compiled build
# -- not what libraries happen to be installed -- determines what llama.cpp can
# actually use, and the Python binding does not cleanly expose that, so we treat
# this as authoritative operator policy (mirroring SKULK_NODE_PARTICIPATION).
LLAMA_CPP_BACKENDS_ENV: Final = "SKULK_LLAMA_CPP_BACKENDS"

# Path to the external ``llama-server`` binary the served-backend engine launches.
# Set this on a node that should serve models via the ``llama_server`` engine
# (e.g. for native MTP). Absent => the node does not advertise ``llama_server``,
# so it is never a placement candidate for served-engine cards. The binary must
# be a build recent enough to expose ``--spec-type`` (>= b9196 for ``draft-mtp``).
LLAMA_SERVER_BIN_ENV: Final = "SKULK_LLAMA_SERVER_BIN"

# Compute backends the ``llama-server`` build was compiled with (comma-separated,
# e.g. "vulkan" or "vulkan,rocm"), same vocabulary as ``SKULK_LLAMA_CPP_BACKENDS``.
# When unset, the served engine falls back to the node's llama.cpp backend
# declaration (the GPU is the same regardless of which engine drives it), then to
# ``cpu``.
LLAMA_SERVER_BACKENDS_ENV: Final = "SKULK_LLAMA_SERVER_BACKENDS"

# Path to the ``vllm`` CLI the vLLM served-backend engine launches (``vllm serve``).
# Set this on a GPU node that should serve models via the ``vllm`` engine. Absent
# => the node does not advertise ``vllm`` and is never a placement candidate for
# vLLM cards. Mirrors ``SKULK_LLAMA_SERVER_BIN``.
VLLM_BIN_ENV: Final = "SKULK_VLLM_BIN"

# Compute backends the vLLM install targets (comma-separated). vLLM is GPU-only in
# our scope, so only ``cuda`` / ``rocm`` are honored (``metal`` / ``vulkan`` /
# ``cpu`` are ignored). When unset, falls back to the node's
# ``SKULK_LLAMA_SERVER_BACKENDS`` then ``SKULK_LLAMA_CPP_BACKENDS`` declaration
# (the GPU is the same whichever engine drives it). Unlike the llama_server probe
# there is no ``cpu`` fallback: a vLLM node with no GPU backend is not useful.
VLLM_BACKENDS_ENV: Final = "SKULK_VLLM_BACKENDS"

# vLLM compute backends we support advertising. GPU-only: NVIDIA CUDA and AMD
# ROCm. vLLM's Vulkan/Metal/CPU paths are out of scope for placement.
_VLLM_COMPUTE_BACKENDS: Final[tuple[ComputeBackend, ...]] = ("cuda", "rocm")

# Advertise the deterministic test video engine (``test_video`` /
# ``test_video-cpu``) when set to a truthy value. The engine needs no hardware
# and no weights; it exists to drive the video substrate in tests and on nodes
# that cannot run a real video engine. Never set on a production node.
TEST_VIDEO_ENGINE_ENV: Final = "SKULK_TEST_VIDEO_ENGINE"

# Interpreter of the ComfyUI environment the ``comfy`` video engine launches
# (``<venv>/bin/python``), and the checkout that holds ``main.py``. Set both to
# use a hand-built ComfyUI; absent, a node with video models enabled provisions
# the pinned checkout and torch wheel set itself (Linux, NVIDIA today).
COMFY_BIN_ENV: Final = "SKULK_COMFY_BIN"
COMFY_ROOT_ENV: Final = "SKULK_COMFY_ROOT"

# Compute backends the ComfyUI install targets (comma-separated). GPU-only, so
# only ``cuda`` / ``rocm`` are honored; unset falls back to the same
# declaration chain vLLM uses, then to the observed GPU vendor.
COMFY_BACKENDS_ENV: Final = "SKULK_COMFY_BACKENDS"

ON_DEMAND_ENGINE_DOWNLOAD_BYTES: Final[dict[EngineType, int]] = {
    "comfy": 7 * 1024**3,
    "vllm": 8 * 1024**3,
    "mlx_video": 128 * 1024**2,
    # Candidate wheels measured 8 MB (CPU), 25 MB (Vulkan) and 30 MB (CUDA,
    # one GPU generation); the figure quoted is the largest, rounded up.
    "audio_cpp_speech": 32 * 1024**2,
}
"""Approximate download a node makes to install an on-demand engine, quoted to
operators before a placement that triggers it (binary gigabytes, matching the
dashboard's byte formatting)."""


def engine_install_notice(engine: str, size_bytes: int) -> str:
    """The sentence an operator sees before a placement installs an engine.

    Args:
        engine: The engine that installs on demand.
        size_bytes: Approximate download, or zero when unknown.

    Returns:
        A one-sentence notice naming the engine and its approximate size.
    """
    name = (
        "video engine"
        if engine == "comfy"
        else "Apple video engine"
        if engine == "mlx_video"
        else "speech engine"
        if engine == "audio_cpp_speech"
        else f"{engine} engine"
    )
    size = (
        (
            f" (about {round(size_bytes / 1024**3)} GB)"
            if size_bytes >= 1024**3
            else f" (about {round(size_bytes / 1024**2)} MB)"
            if size_bytes >= 1024**2
            else f" (about {max(1, round(size_bytes / 1024))} KB)"
        )
        if size_bytes
        else ""
    )
    return (
        f"The {name}{size} will be installed with this model, so placement will "
        "take longer."
    )


ENGINE_UNAVAILABLE_FAILURE_MARKER: Final = "engine-not-installed"
"""Marks a runner that started without its on-demand engine installed. The
worker gives the instance up instead of relaunching into the same gap."""

ENGINE_UNKNOWN_FAILURE_MARKER: Final = "engine-unknown"
"""Marks a runner whose placement names an engine this build does not have.
The worker gives the instance up at once: relaunching cannot make this node
learn an engine."""


ENGINE_PACKAGES_DISABLE_ENV: Final = "SKULK_ENGINE_PACKAGES_DISABLE"
"""Set to ``1`` to make one node ignore installed engine packages entirely.

The node then reads no package from disk, offers no package backend, runs no
package and installs none: it behaves as a build without engine packages.
Packages already on disk are left where they are and come back when the
variable is cleared. The cluster setting ``engines.packages_enabled`` does the
same for every node and is the lever a packaged Skulk has, since a person
cannot change its launch environment."""

EnginePackagesOffSource = Literal["launch", "settings"]
"""What turned engine packages off on this node."""

_settings_lock: Final = threading.Lock()
_settings_answer: tuple[tuple[str, int, int, int] | None, bool] | None = None
"""The saved settings file as last seen (path, inode, change time, size) and
whether it turned packages off. Reading the answer again costs one ``stat``
until the file changes."""


def _engine_packages_off_in_settings() -> bool:
    """Whether the node's saved settings turn engine packages off.

    Settings that cannot be read keep the last answer this process read from
    the same file, and packages stay on when it never read one: a damaged
    file is reported loudly elsewhere and must not also take a node's engines
    away.
    """
    import yaml
    from pydantic import ValidationError

    from skulk.store.config import (
        engine_packages_enabled,
        load_skulk_config,
        resolve_config_path,
    )

    global _settings_answer
    path = resolve_config_path()
    try:
        status = path.stat()
        seen = (str(path.resolve()), status.st_ino, status.st_mtime_ns, status.st_size)
    except OSError:
        seen = None
    with _settings_lock:
        known = _settings_answer
        if known is not None and known[0] == seen:
            return known[1]
        if seen is None:
            off = False
        else:
            try:
                off = not engine_packages_enabled(load_skulk_config(path))
            except (ValidationError, yaml.YAMLError, OSError):
                # The last answer counts only for this same settings file.
                same_file = (
                    known is not None
                    and known[0] is not None
                    and known[0][0] == seen[0]
                )
                off = known[1] if known is not None and same_file else False
        _settings_answer = (seen, off)
        return off


def engine_packages_off_source() -> EnginePackagesOffSource | None:
    """What turned engine packages off for this process, or ``None`` when on.

    Read on every call, so a runner process started by a worker gives the
    same answer as the worker that started it, and a change made in Settings
    is seen without a restart.
    """
    if os.environ.get(ENGINE_PACKAGES_DISABLE_ENV, "").strip() == "1":
        return "launch"
    if _engine_packages_off_in_settings():
        return "settings"
    return None


def engine_packages_disabled() -> bool:
    """Whether this process must ignore installed engine packages."""
    return engine_packages_off_source() is not None


def engine_packages_off_phrase() -> str:
    """How to say where packages were turned off, for a refusal message."""
    if engine_packages_off_source() == "settings":
        return "turned off in Settings"
    return f"{ENGINE_PACKAGES_DISABLE_ENV}=1"


ENGINE_LOAD_REFUSED_FAILURE_MARKER: Final = "engine-load-refused"
"""Marks a runner whose engine package refused to load its model. The refusal
is the engine's answer for this build and checkpoint, so the worker does not
relaunch it: loading again on the same node and build repeats it. It reports
the refusal and the master places the model on the next engine. The node
stays eligible for other models."""


def engine_load_refusal(code: str, reason: str) -> str:
    """The runner failure message for a load an engine package refused.

    The typed ``code`` is kept in a form the worker can read back; the
    engine's own ``reason`` follows for the node's log. Only the code reaches
    replicated state.
    """
    return f"{ENGINE_LOAD_REFUSED_FAILURE_MARKER}[{code}]: {reason[:1024]}"


def engine_load_refusal_code(failure_message: str) -> str | None:
    """Read the typed code back out of a load-refusal failure message."""
    found = re.search(
        rf"{re.escape(ENGINE_LOAD_REFUSED_FAILURE_MARKER)}\[([a-z_]{{1,64}})\]",
        failure_message,
    )
    return None if found is None else found.group(1)


def unknown_engine_refusal(resolved_backend: str | None) -> str | None:
    """Explain why a stamped backend cannot run here, or return ``None``.

    A placement stamps the exact backend its shard must run on. When that
    backend names an engine this build does not implement, nothing here can
    serve it. Before this check such a shard reached the default runner and
    was loaded as an MLX model, which serves the wrong engine without saying
    so.

    A shard with no stamped backend is a different case: it is resolved from
    this node's own probe, as before, and is not refused here.

    Args:
        resolved_backend: The backend tag stamped on the shard, if any.

    Returns:
        A failure message starting with ``ENGINE_UNKNOWN_FAILURE_MARKER``
        when the stamped backend's engine is unknown, otherwise ``None``.
    """
    if resolved_backend is None or engine_of(resolved_backend) is not None:
        return None
    # The tag arrived over the wire: bound what a log or failure record repeats.
    shown = resolved_backend[:64]
    if engine_packages_disabled():
        return (
            f"{ENGINE_UNKNOWN_FAILURE_MARKER}: this node has no engine for "
            f"backend {shown!r}; it is not built into this Skulk build and "
            f"engine packages are turned off here ({engine_packages_off_phrase()})"
        )
    return (
        f"{ENGINE_UNKNOWN_FAILURE_MARKER}: this node has no engine for backend "
        f"{shown!r}; it is not built into this Skulk build and no installed "
        "engine package offers it"
    )


# audio.cpp is absent from the base environment. Only a verified installed
# executable is eligible for placement; the on-demand package preparation path
# sets this variable after it has checked the immutable wheel and binary.
AUDIO_CPP_BIN_ENV: Final = "SKULK_AUDIO_CPP_BIN"
AUDIO_CPP_VULKAN_BIN_ENV: Final = "SKULK_AUDIO_CPP_VULKAN_BIN"
AUDIO_CPP_CUDA_BIN_ENV: Final = "SKULK_AUDIO_CPP_CUDA_BIN"
AUDIO_CPP_SPECS_DIR_ENV: Final = "SKULK_AUDIO_CPP_SPECS_DIR"
AUDIO_CPP_BACKENDS_ENV: Final = "SKULK_AUDIO_CPP_BACKENDS"

# The audio.cpp speech server is a separate pinned build from the music server
# above. One executable serves one compute lane; the primary variable names the
# CPU-capable build, and it also serves any GPU lane its own probe reports.
AUDIO_CPP_SPEECH_BIN_ENV: Final = "SKULK_AUDIO_CPP_SPEECH_BIN"
AUDIO_CPP_SPEECH_VULKAN_BIN_ENV: Final = "SKULK_AUDIO_CPP_SPEECH_VULKAN_BIN"
AUDIO_CPP_SPEECH_CUDA_BIN_ENV: Final = "SKULK_AUDIO_CPP_SPEECH_CUDA_BIN"
AUDIO_CPP_SPEECH_SPECS_DIR_ENV: Final = "SKULK_AUDIO_CPP_SPEECH_SPECS_DIR"
AUDIO_CPP_SPEECH_BUILD_LABEL: Final = "audio.cpp-speech"
"""Prefix of a speech server's build identity, ``<label>@sha256:<executable>``."""
GB10_AUDIO_CPP_CUDA_BUILD: Final = (
    "audio.cpp@sha256:21db727c1f2ec030b93cabffbd09e3c522ceb77fa2ae1092cd96a0f4b0120c9c"
)
"""Exact SM 12.1 package build; broad CUDA claims cannot authorize this binary."""
L40S_AUDIO_CPP_CUDA_BUILD: Final = (
    "audio.cpp@sha256:05f719a638a5152944c00fc724db802ffcc9c99d90a9e772e850a6c92f82ba80"
)
"""Exact amd64 SM 8.9 package build; model support remains signed registry truth."""
WINDOWS_AUDIO_CPP_CUDA_BUILD: Final = (
    "audio.cpp@sha256:c037493fb630a4933e7527a94c8958acfe7b3249de4585dca7c37268589dd0d3"
)
"""Exact Windows x86_64 SM 7.5/8.0/8.6/8.9 package build."""
WINDOWS_AUDIO_CPP_CUDA_TARGETS: Final[frozenset[str]] = frozenset(
    {
        "nvidia:sm-7.5",
        "nvidia:sm-8.0",
        "nvidia:sm-8.6",
        "nvidia:sm-8.9",
    }
)
"""Actual CUDA targets compiled into the managed Windows audio.cpp wheel."""
AUDIO_CPP_CUDA_TARGETS_BY_ARCHITECTURE: Final[dict[str, str]] = {
    "x86_64": "nvidia:sm-8.9",
    "amd64": "nvidia:sm-8.9",
    "aarch64": "nvidia:sm-12.1",
    "arm64": "nvidia:sm-12.1",
}
"""Actual CUDA targets compiled into the managed Linux audio packages."""
AUDIO_CPP_CUDA_TARGETS_BY_BUILD: Final[dict[str, str | frozenset[str]]] = {
    GB10_AUDIO_CPP_CUDA_BUILD: "nvidia:sm-12.1",
    L40S_AUDIO_CPP_CUDA_BUILD: "nvidia:sm-8.9",
    WINDOWS_AUDIO_CPP_CUDA_BUILD: WINDOWS_AUDIO_CPP_CUDA_TARGETS,
}
"""Exact native builds whose compiled target cannot be widened by broad claims."""
AUDIO_CPP_CUDA_BUILDS_BY_ARCHITECTURE: Final[dict[str, str]] = {
    "x86_64": L40S_AUDIO_CPP_CUDA_BUILD,
    "amd64": L40S_AUDIO_CPP_CUDA_BUILD,
    "aarch64": GB10_AUDIO_CPP_CUDA_BUILD,
    "arm64": GB10_AUDIO_CPP_CUDA_BUILD,
}
"""Managed executable selected by each Linux architecture's immutable CUDA wheel."""


def audio_cpp_cuda_hardware_matches(
    required_class: str | AbstractSet[str], hardware_classes: AbstractSet[str]
) -> bool:
    """Check one observed NVIDIA device against a managed wheel's compute class.

    The sidecar does not select a particular accelerator. Multiple devices,
    including other vendors, or unknown SM classes cannot bind its execution and
    memory pool to a device. Linux telemetry may prefer an AMD pool on a mixed
    host, so the presence of one matching NVIDIA device is insufficient.
    ``required_class`` names the wheel's compiled target(s); ``hardware_classes``
    contains live inventory evidence. Return whether that evidence is sufficient.
    """
    allowed = (
        {required_class}
        if isinstance(required_class, str)
        else set(required_class)
    )
    observed = {
        hardware_class
        for hardware_class in hardware_classes
        if hardware_class.startswith("nvidia:sm-")
    }
    return (
        not (hardware_classes & {"amd", "apple", "nvidia:multiple-devices"})
        and len(observed) == 1
        and observed <= allowed
    )


# ComfyUI compute backends Skulk advertises: NVIDIA CUDA and AMD ROCm.
_COMFY_COMPUTE_BACKENDS: Final[tuple[ComputeBackend, ...]] = ("cuda", "rocm")

# Path to the ``ggml-rpc-server`` binary an RPC memory-donor runner launches
# (#328, multi-node GGUF pooling). Optional: when unset, the donor looks for
# ``ggml-rpc-server`` next to the node's ``SKULK_LLAMA_SERVER_BIN`` (the two are
# built together by ``cmake --build build --target ggml-rpc-server llama-server``
# with ``-DGGML_RPC=ON``; note the target was renamed upstream from
# ``rpc-server``).
RPC_SERVER_BIN_ENV: Final = "SKULK_RPC_SERVER_BIN"


def rpc_server_binary() -> str | None:
    """Resolve the ``ggml-rpc-server`` binary path for an RPC donor runner.

    Prefers the explicit ``SKULK_RPC_SERVER_BIN`` override; otherwise looks for
    a ``ggml-rpc-server`` sibling of ``SKULK_LLAMA_SERVER_BIN`` (they are built
    from the same llama.cpp tree). Returns ``None`` when neither yields an
    executable file, in which case the donor runner fails loudly at spawn.
    """
    explicit = os.environ.get(RPC_SERVER_BIN_ENV, "").strip()
    if explicit:
        if _is_executable_file(explicit):
            return explicit
        # #462: without this, a donor spawn failure on a node with a typo'd
        # override reads exactly like the env var was never set.
        logger.error(
            f"{RPC_SERVER_BIN_ENV} is set to {explicit!r} but that path is not "
            "an executable file; RPC donor spawns on this node will fail until "
            "it is fixed or unset."
        )
        return None
    server = os.environ.get(LLAMA_SERVER_BIN_ENV, "").strip()
    if not server:
        return None
    parent = Path(server).resolve().parent
    sibling_name = "ggml-rpc-server.exe" if os.name == "nt" else "ggml-rpc-server"
    sibling = str(parent / sibling_name)
    return sibling if _is_executable_file(sibling) else None


def make_backend_tag(engine: EngineType, compute: ComputeBackend) -> str:
    """Return the compound ``<engine>-<compute>`` tag for an engine + compute pair."""
    return f"{engine}{_TAG_SEPARATOR}{compute}"


def engine_of(tag: str) -> EngineType | None:
    """Return the engine a backend tag selects, or ``None`` if it names no known engine.

    Accepts both compound tags (``llama_cpp-vulkan``) and bare engine tags
    (``llama_cpp``). Returns ``None`` for unrecognized strings so callers can
    skip tags they do not understand rather than crash on forward-compat input.
    """
    for engine in _ENGINES:
        if tag == engine or tag.startswith(f"{engine}{_TAG_SEPARATOR}"):
            return engine
    return None


_PACKAGE_ENGINE_NAME: Final = re.compile(r"^[a-z0-9]+(?:_[a-z0-9]+)*$")


def package_engine_of(tag: str) -> str | None:
    """Return the engine name of a tag shaped like an engine package's, else ``None``.

    Engine packages add engines this build has no name for. Their tags keep
    the built-in shape: ``<engine>`` or ``<engine>-<compute>``, where the
    engine name uses lowercase letters, digits and underscores. A tag that
    names a built-in engine is never a package tag, and neither is a compute
    name on its own or a string of any other shape. Whether a node actually holds such a package is a
    separate question, answered by the node's own inventory.
    """
    if engine_of(tag) is not None:
        return None
    name = tag
    for compute in _COMPUTE_BACKENDS:
        suffix = f"{_TAG_SEPARATOR}{compute}"
        if tag.endswith(suffix):
            name = tag[: -len(suffix)]
            break
    # A compute name alone is never an engine: ``cuda`` is not a package.
    if name in _COMPUTE_BACKENDS or _PACKAGE_ENGINE_NAME.fullmatch(name) is None:
        return None
    return name


def memory_settings_key(tag: str) -> str:
    """Key of a backend's entry in a node's advertised engine memory settings.

    A built-in engine has one entry for all its compute lanes, keyed by the
    engine name. An engine package has one per backend tag, because each lane
    is a separate signed build that declares its own memory need.
    """
    if package_engine_of(tag) is not None:
        return tag
    return tag.split(_TAG_SEPARATOR, 1)[0]


def _engine_name_of(tag: str) -> str | None:
    """The engine a tag selects, built in or packaged."""
    return engine_of(tag) or package_engine_of(tag)


# The hardware an engine needs, in an operator's words, for engines whose
# availability the machine alone decides: every Apple Silicon Mac advertises
# MLX, and every Linux machine the video engine's wheel sets cover advertises
# the video engine before installing it on demand. Each entry also names the
# hardware classes that reveal such a machine, so a node owning the hardware
# without advertising the engine (a failed import, an offline node) keeps the
# detailed message. Engines that also need software a node may lack
# (mlx-audio advertises only when its package imports, vLLM) are deliberately
# absent, so a cluster missing them is never told it is missing hardware it
# already owns. The video engine's AMD class mirrors
# ``provisioning.manifest.COMFY_ROCM_PCI_DEVICE_IDS``; a test keeps them equal.
_ENGINE_HARDWARE: Final[dict[EngineType, tuple[str, frozenset[str]]]] = {
    "mlx": ("an Apple Silicon Mac", frozenset({"platform:darwin"})),
    "mlx_video": (
        "an Apple Silicon Mac with a compatible Metal runtime",
        frozenset({"platform:darwin"}),
    ),
    "comfy": (
        "a Linux or Windows machine with an NVIDIA GPU, or a Linux machine with an AMD Strix Halo GPU",
        frozenset({"nvidia", "amd:pci-1002-1586"}),
    ),
}


def describe_backend_hardware(backends: AbstractSet[str]) -> str | None:
    """Name the hardware a card's backend tags require, in plain words.

    Args:
        backends: The card's compatible backend tags.

    Returns:
        A phrase such as ``"an Apple Silicon Mac"``, or ``None`` when any tag
        names an engine whose availability hardware alone does not decide (or
        names no known engine), so callers keep their detailed message instead
        of claiming a requirement the card does not have.
    """
    descriptions: list[str] = []
    for tag in sorted(backends):
        engine = engine_of(tag)
        entry = _ENGINE_HARDWARE.get(engine) if engine is not None else None
        if entry is None:
            return None
        if entry[0] not in descriptions:
            descriptions.append(entry[0])
    return " or ".join(descriptions) if descriptions else None


def backend_hardware_present(
    backends: AbstractSet[str], hardware_classes: AbstractSet[str]
) -> bool:
    """Whether a node's hardware classes show it owns hardware these backends need.

    Args:
        backends: The card's compatible backend tags.
        hardware_classes: One node's reported hardware classes.

    Returns:
        ``True`` when any tag's engine has a hardware entry whose identifying
        classes the node reports, even if the node advertises no such engine.
    """
    for tag in backends:
        engine = engine_of(tag)
        entry = _ENGINE_HARDWARE.get(engine) if engine is not None else None
        if entry is not None and entry[1] & hardware_classes:
            return True
    return False


# Engines that can serve a model sharded across multiple nodes. MLX has the
# multi-node ring / jaccl path. The served ``llama_server`` engine pools memory
# across nodes via llama.cpp's RPC backend (#328): one driver node runs
# ``llama-server --rpc donor:port,...`` and each donor runs ``ggml-rpc-server``;
# llama.cpp splits weights/KV across the devices itself, so Skulk computes no
# GGUF layer math. The in-process ``llama_cpp`` engine stays single-node: the
# Python binding cannot drive the RPC backend, and its runner asserts
# ``world_size == 1``. This is the single place that capability lives.
_MULTI_NODE_ENGINES: Final[frozenset[EngineType]] = frozenset({"mlx", "llama_server"})


def engine_supports_multi_node(engine: EngineType) -> bool:
    """Whether an engine can serve a model sharded across more than one node.

    Placement uses this to pin a model to a single-node cycle when none of its
    compatible engines can shard across nodes (otherwise the placement would
    download and then crash at runner startup with ``world_size != 1``). MLX
    (ring/jaccl) and the served ``llama_server`` engine (RPC driver + donors,
    #328) are multi-node capable; the in-process ``llama_cpp`` engine is
    single-node (binding gap).
    """
    return engine in _MULTI_NODE_ENGINES


# Modalities each engine's RUNNER can currently exploit on THIS platform.
# This is PLATFORM truth, deliberately separate from the model card: a card's
# [vision] section declares what the MODEL can do (its projector artifact
# exists and is grounded); this table declares which of our runner
# implementations can actually serve it. The served ``llama_server`` engine is
# admitted conditionally below only when a card pins one exact projector; legacy
# cards stay on the in-process compatibility path. Keeping the limitation here
# rather than deleting model capability from cards preserves model/platform
# truth and makes newly compiled cards light up without a broad card sweep.
_VISION_SERVING_ENGINES: Final[frozenset[EngineType]] = frozenset({"mlx", "llama_cpp"})
# Engines with a speech runner: ``mlx_audio`` in process on Apple Silicon, and
# the served ``audio_cpp_speech`` build elsewhere. Which of a card's speech
# features an engine serves is a separate, finer question answered by the
# resolved capability profile; this set only says a speech runner exists.
_SPEECH_SERVING_ENGINES: Final[frozenset[EngineType]] = frozenset(
    {"mlx_audio", "audio_cpp_speech"}
)
_MUSIC_SERVING_ENGINES: Final[frozenset[EngineType]] = frozenset({"audio_cpp"})
_SEPARATION_SERVING_ENGINES: Final[frozenset[EngineType]] = frozenset({"demucs"})
# Engines with an embedding runner: the transformers runner serves ``mlx``
# placements (safetensors cards), and ``llama_server`` runs a dedicated
# ``--embeddings`` server (GGUF cards). Without this gate a card declaring
# another engine placed there and crashed at runner import instead of being
# refused.
_EMBEDDING_SERVING_ENGINES: Final[frozenset[EngineType]] = frozenset(
    {"mlx", "llama_server"}
)
# Lanes qualified only for embeddings. Apple Silicon provisions the Metal
# llama-server so GGUF embedding cards serve on Macs; MLX keeps owning chat on
# the Apple GPU, and opening this lane to other cards would move existing GGUF
# chat placements onto Macs, which has not been qualified there.
_EMBEDDING_ONLY_LANES: Final[frozenset[str]] = frozenset({"llama_server-metal"})
AUDIO_CPP_COMPUTE_BACKENDS: Final[frozenset[str]] = frozenset(
    {
        "audio_cpp-cpu",
        "audio_cpp-metal",
        "audio_cpp-vulkan",
        "audio_cpp-cuda",
        "audio_cpp-rocm",
    }
)
AUDIO_CPP_SPEECH_COMPUTE_BACKENDS: Final[frozenset[str]] = frozenset(
    {
        "audio_cpp_speech-cpu",
        "audio_cpp_speech-vulkan",
        "audio_cpp_speech-cuda",
    }
)
"""Compute lanes the packaged audio.cpp speech server is built for."""
ACE_STEP_COMPUTE_BACKENDS: Final[frozenset[str]] = frozenset(
    {"ace_step-cpu", "ace_step-metal", "ace_step-cuda", "ace_step-rocm"}
)
"""Implemented native ACE device vocabulary; package availability is separate."""

# Engines whose runner binding cannot LOAD a family the served sibling serves
# fine. The in-process ``llama_cpp`` engine runs whatever llama.cpp build the
# pinned llama-cpp-python binding vendors, and that build trails the served
# engine's pin by months; a family that landed upstream in between (Muse
# Glimmer, merged 2026-08-10, first shipped in b10353, while llama-cpp-python
# 0.3.30 vendors a 2026-06-16 build) loads through ``llama_server`` only. The
# call sites key the gate on the card's family identity (family or model
# id, which a card cannot override the way it can override its parser), so
# registry, bundled, and custom cards all hit the same gate; the table of
# affected families is the resolver's, this is the platform consequence. Drop the gate
# for a family once the binding advances past its first supporting build.
_FAMILY_GATED_ENGINES: Final[frozenset[EngineType]] = frozenset({"llama_cpp"})


def platform_compatible_backends(
    compatible_backends: frozenset[str],
    *,
    card_serves_vision: bool,
    card_serves_speech: bool = False,
    card_serves_music: bool = False,
    card_has_native_music_profile: bool = False,
    card_serves_separation: bool = False,
    card_serves_embeddings: bool = False,
    card_has_native_image_profile: bool = False,
    card_has_pinned_projector: bool = False,
    card_supports_tool_calling: bool = False,
    card_vllm_tool_call_parser: str | None = None,
    card_family_predates_in_process_binding: bool = False,
) -> frozenset[str]:
    """Filter a card's declared backends down to what this platform can serve.

    The card's ``compatible_backends`` is MODEL truth (which engines the model's
    artifacts run on); this helper subtracts current PLATFORM limitations (which
    of our runners can exploit the card's declared capabilities) so the two are
    never conflated on the card itself. Today the platform gates are vision
    and speech: a card with a ``[vision]`` section is kept off engines whose
    runner cannot load its projector, and a TTS/STT card is kept off non-speech
    engines until the ``mlx_audio`` runner owns that contract. Placement and the
    worker's engine resolution both apply this filter, keeping master and
    worker in agreement.

    Args:
        compatible_backends: the card's declared backend tags.
        card_serves_vision: whether the card declares a vision capability.
        card_serves_speech: whether the card declares a speech capability.
        card_serves_music: whether the card declares a music workload.
        card_has_native_music_profile: whether the selected native ACE artifacts
            require their own runner; audio.cpp cannot load these components.
        card_serves_separation: whether native source separation is required.
        card_serves_embeddings: whether the card declares a text-embedding
            workload; only engines with an embedding runner remain.
        card_has_native_image_profile: whether complete typed image components
            require the native image runner; legacy image runners cannot load them.
        card_has_pinned_projector: whether a vision card identifies one exact
            immutable projector that the served runner can validate and load.
        card_supports_tool_calling: whether the model exposes tool calling.
        card_vllm_tool_call_parser: exact vLLM parser pinned by the card. vLLM
            tool requests fail closed when this is absent, so those cards are
            not platform-compatible with vLLM for resident tool use.
        card_family_predates_in_process_binding: whether the card resolves to
            a family the in-process llama.cpp binding cannot load yet (see
            ``_FAMILY_GATED_ENGINES``); those cards keep only their served
            llama.cpp backends.

    Returns:
        The subset of tags whose engine can serve everything the card declares.
    """
    # Native ACE has a distinct safetensors/component and execution contract.
    # Never let a generic music or text engine reinterpret those exact files.
    # Actual fixed package/probe/phase admission is enforced by the placer.
    if card_has_native_music_profile:
        if (
            not card_serves_music
            or card_serves_vision
            or card_serves_speech
            or card_serves_embeddings
            or card_serves_separation
            or card_has_native_image_profile
        ):
            return frozenset()
        return expand_engine_backends(compatible_backends) & ACE_STEP_COMPUTE_BACKENDS
    # Legacy image runners do not yet consume the immutable component profile.
    if card_has_native_image_profile:
        filtered = frozenset(
            tag
            for tag in expand_engine_backends(compatible_backends)
            if tag
            in {
                f"stable_diffusion_cpp-{compute}"
                for compute in ("metal", "cuda", "vulkan", "rocm")
            }
        )
    else:
        filtered = frozenset(
            tag
            for tag in compatible_backends
            if engine_of(tag) not in {"stable_diffusion_cpp", "ace_step"}
        )
    if card_serves_vision:
        vision_engines = (
            _VISION_SERVING_ENGINES | frozenset({"llama_server"})
            if card_has_pinned_projector
            else _VISION_SERVING_ENGINES
        )
        filtered = frozenset(
            tag
            for tag in filtered
            if (engine := engine_of(tag)) is None or engine in vision_engines
        )
    if card_serves_speech:
        filtered = frozenset(
            tag
            for tag in filtered
            if (engine := engine_of(tag)) is None or engine in _SPEECH_SERVING_ENGINES
        )
        # The served speech engine is placed by compute lane, never by its
        # bare name: the lane decides which executable runs and which memory
        # pool the model is admitted against. A card naming the bare engine
        # accepts every lane; a card naming lanes keeps exactly those.
        served = frozenset(
            tag for tag in filtered if engine_of(tag) == "audio_cpp_speech"
        )
        if served:
            filtered = (filtered - served) | (
                expand_engine_backends(served) & AUDIO_CPP_SPEECH_COMPUTE_BACKENDS
            )
    else:
        # The speech server holds speech families only; a text, music or
        # embedding card that names its engine cannot be loaded by it.
        filtered = frozenset(
            tag for tag in filtered if engine_of(tag) != "audio_cpp_speech"
        )
    if card_serves_music:
        filtered = frozenset(
            tag
            for tag in expand_engine_backends(filtered)
            if (engine := engine_of(tag)) is None
            or (engine in _MUSIC_SERVING_ENGINES and tag in AUDIO_CPP_COMPUTE_BACKENDS)
        )
    if card_serves_separation:
        filtered = frozenset(
            tag
            for tag in expand_engine_backends(filtered)
            if engine_of(tag) in _SEPARATION_SERVING_ENGINES
            and tag in {"demucs-cpu", "demucs-metal", "demucs-cuda", "demucs-rocm"}
        )
    else:
        # A native separator cannot load a text/speech/music model merely
        # because a broad card or operator declaration names its engine.
        filtered = frozenset(tag for tag in filtered if engine_of(tag) != "demucs")
    if card_serves_embeddings:
        filtered = frozenset(
            tag
            for tag in filtered
            if (engine := engine_of(tag)) is None
            or engine in _EMBEDDING_SERVING_ENGINES
        )
        # A bare engine tag does not expand to an embedding-only lane, so an
        # embedding card declaring the bare engine opts in here.
        filtered |= frozenset(
            lane for lane in _EMBEDDING_ONLY_LANES if engine_of(lane) in filtered
        )
    else:
        filtered = filtered - _EMBEDDING_ONLY_LANES
    if card_supports_tool_calling and card_vllm_tool_call_parser is None:
        filtered = frozenset(tag for tag in filtered if engine_of(tag) != "vllm")
    if card_family_predates_in_process_binding:
        filtered = frozenset(
            tag for tag in filtered if engine_of(tag) not in _FAMILY_GATED_ENGINES
        )
    return filtered


def runtime_backends_for_builds(
    backends: frozenset[str],
    engine_builds: Mapping[str, str],
    hardware_classes: frozenset[str],
    *,
    image_family: str | None = None,
    native_image_families: Mapping[str, tuple[str, ...]] | None = None,
) -> frozenset[str]:
    """Remove known build requirements that conflict with this node or model.

    Installed operator binaries retain their runtime-probed compatibility.
    Published package requirements cannot be bypassed by declaring an engine.
    ``image_family`` additionally checks known native model implementations;
    qualification history never restricts the returned backend set.
    """
    from skulk.provisioning.stable_diffusion_cpp import (
        native_image_build_hardware_matches,
        native_image_build_supports_family,
    )

    allowed = set(backends)
    for backend in backends:
        build = engine_builds.get(backend)
        if build is None:
            continue
        if backend == "audio_cpp-cuda":
            required = AUDIO_CPP_CUDA_TARGETS_BY_BUILD.get(build)
            if required is not None and not audio_cpp_cuda_hardware_matches(
                required, hardware_classes
            ):
                allowed.discard(backend)
        if engine_of(backend) == "stable_diffusion_cpp" and (
            not native_image_build_hardware_matches(build, hardware_classes)
            or (
                image_family is not None
                and not native_image_build_supports_family(
                    build, image_family, native_image_families
                )
            )
        ):
            allowed.discard(backend)
    return frozenset(allowed)


def expand_engine_backends(compatible_backends: AbstractSet[str]) -> frozenset[str]:
    """Expand an engine requirement into compute tags without prescribing hardware.

    Bare engine declarations accept any compute lane that the runtime actually
    advertises. Explicit compound tags retain their narrower runtime requirement.
    Unknown identifiers remain available to independently implemented engines.
    This is model compatibility, not evidence of a physical qualification.
    """
    expanded = set(compatible_backends)
    for tag in compatible_backends:
        if engine_of(tag) == tag:
            if tag == "ace_step":
                expanded.update(ACE_STEP_COMPUTE_BACKENDS)
                continue
            # An embedding-only lane is never implied by a bare engine tag:
            # a card names it, or the embedding gate in
            # ``platform_compatible_backends`` opts embedding cards in.
            # Otherwise every expansion (placement, the worker's fallback
            # check, resolution) would reopen it to chat cards.
            expanded.update(
                lane
                for compute in _COMPUTE_BACKENDS
                if (lane := f"{tag}-{compute}") not in _EMBEDDING_ONLY_LANES
            )
        elif package_engine_of(tag) == tag:
            # A bare package engine name accepts whichever lane a node holds.
            expanded.update(f"{tag}-{compute}" for compute in _COMPUTE_BACKENDS)
    return frozenset(expanded)


def resolve_node_backend(
    compatible_backends: frozenset[str],
    backend_preference: tuple[str, ...],
    node_backends: frozenset[str],
) -> str | None:
    """Resolve the winning backend TAG a node should use to serve a model.

    Intersects the card's ``compatible_backends`` (hard filter) with the node's
    advertised ``node_backends``, orders the result by ``backend_preference``
    (preferred tags first, then the rest deterministically), and returns the top
    tag (e.g. ``"llama_cpp-vulkan"``). With no preference that applies, a
    built-in engine is chosen ahead of an installed engine package. Returns
    ``None`` when the node advertises none of the model's compatible backends. This is the single point that turns
    the backend-tag vocabulary into a concrete choice; both the master (to stamp
    ``resolved_backend`` on a shard at placement, #330) and the worker (to pick a
    runner) go through it so the two cannot disagree.
    """
    intersection = expand_engine_backends(compatible_backends) & node_backends
    # Prefer an actual compute lane when a node also publishes its legacy bare
    # engine alias. Native runners need that lane for device and memory binding.
    intersection = frozenset(
        tag
        for tag in intersection
        if _engine_name_of(tag) != tag
        or not any(
            _engine_name_of(other) == tag and other != tag for other in intersection
        )
    )
    if not intersection:
        return None
    ordered = [
        tag
        for preference in backend_preference
        for tag in sorted(intersection, key=lambda item: (item.endswith("-cpu"), item))
        if tag == preference
        or (
            _engine_name_of(preference) == preference
            and _engine_name_of(tag) == preference
        )
    ]
    # Fallback for tags outside the card's preference list: deterministic, but
    # never let a CPU compute tag beat a GPU tag on alphabetical accident --
    # GPU serving dominates CPU for every model class we ship, and a card
    # without an explicit llama_server preference would otherwise resolve
    # ``llama_server-cpu`` over ``llama_server-vulkan`` and run ``-ngl 0`` on a
    # GPU-admitted node. Platform default, not card policy.
    #
    # An installed engine package ranks after every built-in engine here, CPU
    # ones included. Nothing has chosen it: a package is used when a
    # preference names it or when it is the only compatible engine the node
    # has, so installing one never moves a model that was already served by a
    # built-in engine. Without a package tag the order is what it always was.
    ordered += [
        tag
        for tag in sorted(
            intersection,
            key=lambda tag: (
                package_engine_of(tag) is not None,
                tag.endswith(f"{_TAG_SEPARATOR}cpu"),
                tag,
            ),
        )
        if tag not in ordered
    ]
    return ordered[0]


def resolve_node_engine(
    compatible_backends: frozenset[str],
    backend_preference: tuple[str, ...],
    node_backends: frozenset[str],
) -> EngineType | None:
    """Resolve which engine a node should use to serve a model.

    Thin wrapper over :func:`resolve_node_backend` that maps the winning tag to
    its engine. Returns ``None`` when the node advertises none of the model's
    compatible backends (which placement should already have ruled out, so the
    caller treats it as "fall back to the default engine").
    """
    tag = resolve_node_backend(compatible_backends, backend_preference, node_backends)
    return engine_of(tag) if tag is not None else None


def probe_node_backends() -> frozenset[str]:
    """Return the backend tags this node can actually serve.

    Backed by the Node Facts subsystem (#614): one probe pass per process
    gathers what the node observes about its hardware, software, and declared
    configuration (``skulk.facts.probe``), and a pure derivation turns that
    into advertised tags (``skulk.facts.derive``). Detection creates
    capability, ``SKULK_*_BACKENDS`` declarations override it, and every
    disagreement between the two is a loud
    :class:`~skulk.shared.types.node_facts.CapabilityConflict` (logged at
    startup and advertised on ``NodeResources`` into ``nodeHealth``) -- never a
    silent CPU default (#609, #612, #462).

    macOS nodes advertise ``{"mlx", "mlx-metal"}`` (plus ``mlx_audio`` tags
    when importable); any node with an importable ``llama_cpp`` adds its
    llama.cpp tags; a node with ``SKULK_LLAMA_SERVER_BIN`` set adds served
    tags derived from its declaration, the binary's own ``--list-devices``
    report, or observed GPU hardware, in that order; a GPU node with
    ``SKULK_VLLM_BIN`` set adds its ``vllm`` tags. A matching managed runtime
    adds installed or on-demand vLLM tags; startup never downloads that runtime.

    The result is cached for the process lifetime (the same contract as any
    import-time capability): installing a dependency or changing an env var
    requires a restart to notice, and every consumer reads the same snapshot.
    """
    # Function-level import: skulk.facts imports this module for the tag
    # vocabulary, so importing it at module level would be a cycle.
    from skulk.facts import current_backend_derivation

    return current_backend_derivation().backends
