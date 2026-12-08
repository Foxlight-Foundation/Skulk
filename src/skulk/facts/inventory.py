"""Open engine-build and hardware-class inventory derived from node facts."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import re
import subprocess
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import cast

from skulk.shared.backends import (
    AUDIO_CPP_SPEECH_BUILD_LABEL,
    EngineType,
    engine_of,
)
from skulk.shared.types.node_facts import EngineBinaryFact, NodeFacts
from skulk.utils.git_checkout import read_checkout_head

_ENGINE_DISTRIBUTIONS: dict[EngineType, tuple[str, str]] = {
    "mlx": ("mlx", "mlx"),
    "mlx_audio": ("mlx-audio", "mlx-audio"),
    "llama_cpp": ("llama-cpp-python", "llama-cpp-python"),
    "vllm": ("vllm", "vllm"),
}
_HARDWARE_TOKEN = re.compile(r"[^a-z0-9.]+")
_VERSION_TOKEN = re.compile(r"(?i)(?:vllm\s+)?(\d[0-9A-Za-z.+_-]*)")


@lru_cache(maxsize=None)
def _distribution_build(engine: EngineType) -> str | None:
    """Return the installed distribution identity for one known Python engine."""
    distribution = _ENGINE_DISTRIBUTIONS.get(engine)
    if distribution is None:
        return None
    package, label = distribution
    try:
        return f"{label}@{importlib.metadata.version(package)}"
    except importlib.metadata.PackageNotFoundError:
        return None


def _fresh_binary_digest(configured_path: str) -> str | None:
    """Hash the current executable bytes, including after an in-place replacement."""
    path = Path(configured_path)
    try:
        digest_builder = hashlib.sha256()
        with path.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                digest_builder.update(chunk)
        digest = digest_builder.hexdigest()
    except OSError:
        return None
    return digest


@lru_cache(maxsize=8)
def _binary_digest(configured_path: str) -> str | None:
    """Cache the identity of established served-engine binaries."""
    return _fresh_binary_digest(configured_path)


def _binary_build(
    label: str, binary: EngineBinaryFact, *, fresh: bool = False
) -> str | None:
    """Return a content-bound build identity for one configured executable."""
    if binary.state != "ok" or binary.configured_path is None:
        return None
    digest = (
        _fresh_binary_digest(binary.configured_path)
        if fresh
        else _binary_digest(binary.configured_path)
    )
    if digest is None:
        return None
    return f"{label}@sha256:{digest}"


@lru_cache(maxsize=8)
def _binary_version(configured_path: str) -> str | None:
    """Read one configured CLI's bounded version output once per process."""
    try:
        completed = subprocess.run(  # noqa: S603 - operator-configured engine path
            [configured_path, "--version"],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    output = completed.stdout.strip().splitlines()
    if not output:
        return None
    match = _VERSION_TOKEN.fullmatch(output[0].strip())
    return match.group(1) if match is not None else None


def _vllm_build(binary: EngineBinaryFact) -> str | None:
    """Return the configured vLLM environment's own distribution version."""
    if binary.state != "ok" or binary.configured_path is None:
        return None
    from skulk.provisioning.vllm_runtime import managed_vllm_build

    managed = managed_vllm_build(binary.configured_path)
    if managed is not None:
        return managed
    version = _binary_version(binary.configured_path)
    return f"vllm@{version}" if version is not None else None


@lru_cache(maxsize=8)
def _git_head(checkout: str) -> str | None:
    """Read one checkout's HEAD commit once per process, from its files.

    Running git here would open the command line tools dialog on a Mac that
    lacks them; the checkout's own files answer the same question.
    """
    return read_checkout_head(Path(checkout))


_TORCH_VERSION_SENTINEL = "skulk-torch="
_TORCH_VERSION = re.compile(r"^[0-9][A-Za-z0-9.+_-]{0,63}$")


@lru_cache(maxsize=8)
def _comfy_torch(interpreter: str) -> str | None:
    """Read the torch build the ComfyUI interpreter runs, once per process.

    The interpreter prints the version behind a sentinel on its own line and
    only a line of that exact shape counts, so a banner, a warning, or a
    wrapper's chatter on stdout cannot become the advertised build.
    """
    try:
        completed = subprocess.run(  # noqa: S603 - operator-configured interpreter
            [
                interpreter,
                "-c",
                f"import torch; print('{_TORCH_VERSION_SENTINEL}' + torch.__version__)",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    versions = [
        line[len(_TORCH_VERSION_SENTINEL) :].strip()
        for line in completed.stdout.splitlines()
        if line.startswith(_TORCH_VERSION_SENTINEL)
    ]
    if len(versions) != 1 or not _TORCH_VERSION.fullmatch(versions[0]):
        return None
    return versions[0]


def _comfy_build(facts: NodeFacts) -> str | None:
    """Return the ComfyUI checkout's commit, and its torch, as the build identity.

    The checkout is the build truth: a managed install is the pinned commit
    by construction, and a hand-built install is whatever its HEAD says. The
    torch build the interpreter runs is part of what serves a render (the
    same checkout on cu130 and on ROCm are different engines), so it joins
    the identity as ``comfy@<commit>/torch@<version>`` whenever the
    interpreter answers; a checkout whose torch cannot be read keeps the
    commit-only form.
    """
    if facts.comfy_root_state != "ok" or facts.comfy_root is None:
        return None
    head = _git_head(facts.comfy_root)
    if head is None:
        return None
    interpreter = (
        facts.comfy_binary.configured_path
        if facts.comfy_binary.state == "ok"
        else None
    )
    torch = _comfy_torch(interpreter) if interpreter is not None else None
    return f"comfy@{head}/torch@{torch}" if torch is not None else f"comfy@{head}"


def _declared_engine_builds(environ: Mapping[str, str]) -> dict[str, str]:
    """Parse optional open engine/tag build overrides from JSON configuration."""
    raw = environ.get("SKULK_ENGINE_BUILDS", "{}").strip() or "{}"
    parsed = cast("object", json.loads(raw))
    if not isinstance(parsed, dict):
        raise ValueError("SKULK_ENGINE_BUILDS must be a JSON object of strings")
    entries = cast("dict[object, object]", parsed)
    if any(
        not isinstance(key, str)
        or not key.strip()
        or not isinstance(value, str)
        or not value.strip()
        for key, value in entries.items()
    ):
        raise ValueError("SKULK_ENGINE_BUILDS must be a JSON object of strings")
    return {str(key).strip(): str(value).strip() for key, value in entries.items()}


def comfy_base_build(facts: NodeFacts) -> str | None:
    """Read the configured Comfy checkout and its actual interpreter's torch build."""
    return _comfy_build(facts)


def engine_build_inventory(
    backends: frozenset[str],
    facts: NodeFacts,
    *,
    environ: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Return exact build identities keyed by every advertised engine/backend tag.

    Python packages use their installed distribution version. Configured served
    binaries use their SHA-256 digest. ``SKULK_ENGINE_BUILDS`` can provide an
    exact identity for a new engine or override a known engine/tag when its
    canonical upstream build identifier is more useful than a local file hash.
    """
    declared = _declared_engine_builds(os.environ if environ is None else environ)
    discovered: dict[EngineType, str] = {}
    for backend in backends:
        engine = engine_of(backend)
        if engine is None or engine in discovered:
            continue
        build = _distribution_build(engine)
        if engine == "llama_server":
            build = _binary_build("llama.cpp", facts.llama_server_binary)
        elif engine == "stable_diffusion_cpp":
            build = facts.stable_diffusion_cpp_probe.build_identity
        elif engine == "mlx_video":
            build = facts.mlx_video_build_identity
        elif engine == "vllm":
            # vLLM normally lives in its own managed virtual environment, so
            # the Skulk environment's package metadata is not its build truth.
            build = _vllm_build(facts.vllm_binary) or next(iter(facts.vllm_installable_builds.values()), None)
        elif engine == "comfy":
            build = _comfy_build(facts)
        elif engine in ("audio_cpp", "audio_cpp_speech"):
            continue  # each audio.cpp lane may have a different executable digest
        if build is not None:
            discovered[engine] = build

    inventory: dict[str, str] = {}
    for backend in backends:
        engine = engine_of(backend)
        if engine is None:
            # An engine package's build is its measured manifest digest. A
            # declared string cannot stand in for it: the runner looks the
            # stamped build up by that digest.
            package_build = facts.engine_package_builds.get(backend)
            if package_build is not None:
                inventory[backend] = package_build
            continue
        # A declared build string cannot stand in for this engine's measured
        # executable digest when registry support is exact-build bound.
        if engine == "stable_diffusion_cpp":
            build = facts.stable_diffusion_cpp_probe.build_identity
        elif engine == "mlx_video":
            build = facts.mlx_video_build_identity
        elif engine == "audio_cpp":
            binary = facts.audio_cpp_binary
            if (
                (backend == "audio_cpp-vulkan" or (backend == "audio_cpp" and binary.state != "ok"))
                and facts.audio_cpp_vulkan_binary.state == "ok"
                and facts.audio_cpp_vulkan_probe.outcome == "ready"
                and "vulkan" in facts.audio_cpp_vulkan_probe.computes
            ):
                binary = facts.audio_cpp_vulkan_binary
            if (
                (backend == "audio_cpp-cuda" or (backend == "audio_cpp" and binary.state != "ok"))
                and facts.audio_cpp_cuda_binary.state == "ok"
                and facts.audio_cpp_cuda_probe.outcome == "ready"
                and "cuda" in facts.audio_cpp_cuda_probe.computes
            ):
                binary = facts.audio_cpp_cuda_binary
            build = _binary_build("audio.cpp", binary, fresh=True)
        elif engine == "audio_cpp_speech":
            build = _audio_cpp_speech_build(facts, backend)
        elif engine == "vllm" and "/recipe@sha256:" in discovered.get(engine, ""):
            # A managed recipe is measured runtime truth, not a declaration.
            build = discovered[engine]
        elif engine == "comfy" and backend in facts.comfy_extension_installed_builds:
            # Overlay verification binds these bytes to the measured base and
            # interpreter; a declaration cannot rewrite that runtime identity.
            build = facts.comfy_extension_installed_builds[backend]
        else:
            build = declared.get(backend) or declared.get(engine) or discovered.get(engine)
        if build is None:
            continue
        inventory[backend] = build
        inventory.setdefault(engine, build)
    if "audio_cpp" in backends:
        primary = _binary_build("audio.cpp", facts.audio_cpp_binary, fresh=True)
        if primary is not None:
            inventory["audio_cpp"] = primary
    return dict(sorted(inventory.items()))


def _audio_cpp_speech_build(facts: NodeFacts, backend: str) -> str | None:
    """Return the measured build of the speech server that serves one tag.

    A lane's own executable wins over the primary one, which serves every
    lane its probe lists. The bare engine tag reports the primary executable,
    or else the first usable lane's.
    """
    usable = [
        lane
        for lane in facts.audio_cpp_speech_lanes
        if lane.binary.state == "ok" and lane.probe.outcome == "ready"
    ]
    compute = backend.removeprefix("audio_cpp_speech").removeprefix("-")
    chosen = next(
        (
            lane
            for lane in usable
            if compute
            and lane.variant == compute
            and compute in lane.probe.computes
        ),
        None,
    ) or next(
        (
            lane
            for lane in usable
            if lane.variant == "cpu" and (not compute or compute in lane.probe.computes)
        ),
        None,
    )
    if chosen is None and not compute and usable:
        chosen = usable[0]
    if chosen is None:
        return None
    return _binary_build(AUDIO_CPP_SPEECH_BUILD_LABEL, chosen.binary, fresh=True)


def hardware_class_inventory(facts: NodeFacts) -> frozenset[str]:
    """Return open stable hardware identifiers derived from observed node facts."""
    classes = {f"platform:{facts.platform.lower()}"}
    if sum(gpu.vendor.lower() == "nvidia" for gpu in facts.gpus) > 1:
        classes.add("nvidia:multiple-devices")
    for gpu in facts.gpus:
        vendor = gpu.vendor.lower()
        classes.add(vendor)
        if vendor == "apple":
            # Keep the established generic constraint while adding the observed
            # chip class, so qualification can select a measured Apple target.
            classes.add("apple:apple-gpu")
        name = _HARDWARE_TOKEN.sub("-", gpu.name.lower()).strip("-")
        if name and name != "unknown":
            classes.add(f"{vendor}:{name}")
        if gpu.pci_device_id is not None:
            classes.add(f"{vendor}:pci-{gpu.pci_device_id.replace(':', '-')}")
        if vendor == "amd" and gpu.gpu_architecture is not None:
            classes.add(f"amd:{gpu.gpu_architecture}")
        if vendor == "nvidia":
            # Preserve uncertainty when another NVIDIA device has a known SM;
            # otherwise aggregate classes could hide an unqualified device.
            classes.add(f"nvidia:sm-{gpu.compute_capability or 'unknown'}")
    return frozenset(classes)


def native_image_family_inventory(facts: NodeFacts) -> dict[str, tuple[str, ...]]:
    """Bind implemented native-image families to the executable actually probed.

    An empty legacy probe supplies no new restriction. Fresh probes always carry
    source-derived or explicitly reported capabilities, including backports.
    """
    probe = facts.stable_diffusion_cpp_probe
    if probe.outcome != "ready" or probe.build_identity is None or not probe.model_families:
        return {}
    return {probe.build_identity: probe.model_families}
