"""Gathering side of Node Facts: observe hardware, software, and declarations.

Every probe here is passive and degradation-safe: a failing or absent source
yields "not observed" (never a fabricated value, never an exception out of
:func:`gather_node_facts`). Effects are injectable so the whole record can be
produced synthetically in tests without hardware.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Literal, cast, final

from loguru import logger

from skulk.shared.types.node_facts import (
    AudioCppProbe,
    AudioCppSpeechLane,
    EngineBinaryFact,
    EngineBinaryState,
    GpuDeviceFact,
    LlamaServerDeviceProbe,
    NodeFacts,
    StableDiffusionCppProbe,
)

# Import lazily-safe helpers from the existing collectors rather than growing
# sibling probe logic (#614: nobody probes ad hoc; existing gatherers become
# sources for this one record).
from skulk.utils.info_gatherer.nvidia_gpu import NvmlLike, load_nvml
from skulk.utils.info_gatherer.system_info import observe_apple_chip
from skulk.utils.info_gatherer.windows_gpu import (
    DxgiAdapterReading,
    dxgi_gpu_facts,
    read_dxgi_adapters,
)


@final
class _MemoryInfoLike:
    """The slice of NVML's memory-info struct this probe reads."""

    total: int


_DRM_ROOT = Path("/sys/class/drm")
_KFD_ROOT = Path("/sys/class/kfd/kfd/topology/nodes")

# Filesystem markers that an NVIDIA device is present even when NVML is not
# importable: the kernel driver's proc node, the device nodes udev creates, and
# the vendor CLI. Any one of them is positive evidence of hardware the node
# cannot fully detect (#612).
_NVIDIA_PRESENCE_PATHS = (
    Path("/proc/driver/nvidia/version"),
    Path("/dev/nvidia0"),
)

# How long `llama-server --list-devices` may take before we call the probe
# failed. CUDA context initialization on a cold driver takes several seconds,
# and on Windows a cold Smart App Control / Defender scan of ggml-vulkan.dll
# or ggml-cuda.dll plus ICD initialization was measured at ~18.5s on first run.
_LIST_DEVICES_TIMEOUT_SECONDS = 45.0 if sys.platform == "win32" else 20.0

# Device lines look like "  CUDA0: NVIDIA A100 80GB PCIe (81037 MiB, ...)" /
# "  Vulkan0: AMD Radeon Graphics (RADV GFX1151) ...". The backend prefix maps
# onto our compute vocabulary; HIP is ROCm's runtime name in some builds.
_DEVICE_LINE = re.compile(r"^\s*([A-Za-z]+)\d+\s*:")
_DEVICE_PREFIX_TO_COMPUTE = {
    "cuda": "cuda",
    "vulkan": "vulkan",
    "rocm": "rocm",
    "hip": "rocm",
    # llama.cpp's Metal backend names its devices "MTL0"; the macOS build's
    # Metal lane serves embeddings (derivation advertises it on macOS only).
    "mtl": "metal",
}

_AUDIO_CPP_DEVICE_COMPUTES = {
    "MTL": "metal",
    "VK": "vulkan",
    "VULKAN": "vulkan",
    "CUDA": "cuda",
    "HIP": "rocm",
    "CPU": "cpu",
}
_AUDIO_CPP_DEVICE_LINE = re.compile(r"^\s*([A-Za-z]+):\d+\s+", re.MULTILINE)

_LLAMA_CPP_PROBE_SCRIPT = (
    "import json\n"
    "try:\n"
    "    import llama_cpp\n"
    "except Exception:\n"
    "    print(json.dumps({'importable': False, 'gpu_offload': None}))\n"
    "else:\n"
    "    try:\n"
    "        offload = bool(llama_cpp.llama_supports_gpu_offload())\n"
    "    except Exception:\n"
    "        offload = None\n"
    "    print(json.dumps({'importable': True, 'gpu_offload': offload}))\n"
)
_LLAMA_CPP_PROBE_LOCK = threading.Lock()
_LLAMA_CPP_PROBE_CACHE: dict[tuple[str, str, str, str], tuple[bool, bool | None]] = {}

_MLX_AUDIO_PROBE_SCRIPT = (
    "import json\n"
    "try:\n"
    "    import mlx_audio\n"
    "except Exception:\n"
    "    print(json.dumps({'importable': False}))\n"
    "else:\n"
    "    print(json.dumps({'importable': True}))\n"
)
_MLX_AUDIO_PROBE_LOCK = threading.Lock()
_MLX_AUDIO_PROBE_CACHE: dict[tuple[str, str], bool] = {}


def probe_mlx_audio(env: Mapping[str, str] | None = None) -> bool:
    """Probe ``mlx_audio`` importability without loading it into the main daemon.

    Importing ``mlx_audio`` in-process retains the package (and any native/ML
    dependencies its ``__init__`` pulls in) permanently inside the control-plane
    process even though speech runs in spawned worker subprocesses. Running the
    one-shot probe in a short-lived ``-P`` child interpreter preserves ABI/import
    failure detection while keeping main-node RSS clean.
    """
    if "mlx_audio" in sys.modules:
        loaded = cast(object, sys.modules["mlx_audio"])
        return loaded is not None

    try:
        spec = importlib.util.find_spec("mlx_audio")
    except (ImportError, ValueError, AttributeError):
        return False
    if spec is None:
        return False

    cache_key = (sys.executable, spec.origin or "")
    with _MLX_AUDIO_PROBE_LOCK:
        cached = _MLX_AUDIO_PROBE_CACHE.get(cache_key)
    if cached is not None:
        return cached

    effective_env = os.environ if env is None else env
    importable = False
    try:
        completed = subprocess.run(  # noqa: S603 - fixed probe snippet under current interpreter
            [sys.executable, "-P", "-c", _MLX_AUDIO_PROBE_SCRIPT],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=_LIST_DEVICES_TIMEOUT_SECONDS,
            env=dict(effective_env),
            check=False,
        )
        if completed.returncode == 0:
            for line in reversed(completed.stdout.splitlines()):
                stripped = line.strip()
                if not stripped.startswith("{"):
                    continue
                parsed = cast(object, json.loads(stripped))
                if isinstance(parsed, dict):
                    raw_imp = cast(dict[str, object], parsed).get("importable")
                    if isinstance(raw_imp, bool):
                        importable = raw_imp
                        break
        else:
            logger.debug(
                f"mlx_audio subprocess probe exited with code {completed.returncode}"
            )
    except Exception as error:  # noqa: BLE001 - never-raises contract
        logger.debug(f"mlx_audio subprocess probe failed: {error}")

    with _MLX_AUDIO_PROBE_LOCK:
        _MLX_AUDIO_PROBE_CACHE[cache_key] = importable
    return importable


def probe_llama_cpp(
    env: Mapping[str, str] | None = None,
) -> tuple[bool, bool | None]:
    """Probe ``llama_cpp`` availability and GPU offload without loading GPU libs in-process.

    Importing ``llama_cpp`` and calling ``llama_supports_gpu_offload()`` inside
    the main ``skulk`` process permanently maps ~165–185 MB of CUDA/Vulkan/LLVM
    driver shared libraries and spawns permanent CUDA driver threads even on
    nodes that only serve via ``llama-server``. Running the one-shot probe in a
    short-lived child interpreter reclaims 100% of those driver mappings on exit.
    """
    if "llama_cpp" in sys.modules:
        loaded = cast(object, sys.modules["llama_cpp"])
        if loaded is None:
            return False, None
        try:
            supports = getattr(loaded, "llama_supports_gpu_offload", None)
            if callable(supports):
                return True, bool(supports())
            return True, None
        except Exception:  # noqa: BLE001 - binding/ABI quirk means "unverifiable"
            return True, None

    try:
        spec = importlib.util.find_spec("llama_cpp")
    except (ImportError, ValueError, AttributeError):
        return False, None
    if spec is None:
        return False, None

    effective_env = os.environ if env is None else env
    cache_key = (
        sys.executable,
        spec.origin or "",
        effective_env.get("LD_LIBRARY_PATH", ""),
        effective_env.get("CUDA_VISIBLE_DEVICES", ""),
    )
    with _LLAMA_CPP_PROBE_LOCK:
        cached = _LLAMA_CPP_PROBE_CACHE.get(cache_key)
    if cached is not None:
        return cached

    result: tuple[bool, bool | None] = (False, None)
    try:
        completed = subprocess.run(  # noqa: S603 - fixed probe snippet under current interpreter
            [sys.executable, "-P", "-c", _LLAMA_CPP_PROBE_SCRIPT],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=_LIST_DEVICES_TIMEOUT_SECONDS,
            env=dict(effective_env),
            check=False,
        )
        if completed.returncode == 0:
            for line in reversed(completed.stdout.splitlines()):
                stripped = line.strip()
                if not stripped.startswith("{"):
                    continue
                parsed = cast(object, json.loads(stripped))
                if isinstance(parsed, dict):
                    parsed_map = cast(dict[str, object], parsed)
                    raw_imp = parsed_map.get("importable")
                    raw_off = parsed_map.get("gpu_offload")
                    if isinstance(raw_imp, bool) and (
                        raw_off is None or isinstance(raw_off, bool)
                    ):
                        result = (raw_imp, raw_off)
                        break
        else:
            logger.debug(
                f"llama_cpp subprocess probe exited with code {completed.returncode}"
            )
    except Exception as error:  # noqa: BLE001 - never-raises contract
        logger.debug(f"llama_cpp subprocess probe failed: {error}")

    with _LLAMA_CPP_PROBE_LOCK:
        _LLAMA_CPP_PROBE_CACHE[cache_key] = result
    return result


def probe_audio_cpp(binary: str) -> AudioCppProbe:
    """Verify the pinned audio.cpp server answers version and device probes.

    A compiled backend is advertised only when its device actually enumerates.
    A loader error, bad source revision, or timeout leaves the engine absent.
    """
    from skulk.provisioning.audio_cpp import (
        AUDIO_CPP_SOURCE_REVISION,
        verified_cached_audio_cpp_binary,
    )

    # Upstream's v0.8.2 CLI prints a short git revision. Trust that abbreviated
    # output only for a binary reverified against our immutable wheel pin.
    return _probe_audio_cpp_server(
        binary,
        revision_matches=lambda printed: printed == AUDIO_CPP_SOURCE_REVISION
        or (
            AUDIO_CPP_SOURCE_REVISION.startswith(printed)
            and verified_cached_audio_cpp_binary(Path(binary))
        ),
        revision_mismatch_detail=(
            "audio.cpp source revision differs from the pinned v0.8.2 build"
        ),
    )


def probe_audio_cpp_speech(binary: str) -> AudioCppProbe:
    """Verify an audio.cpp speech server answers version and device probes.

    The speech server is a separate pinned build from the music server. Its
    CLI prints an abbreviated commit, so a printed revision of at least seven
    characters that prefixes the pin is accepted. That is a check against a
    server of another release, not an integrity check: a managed install is
    bound to its wheel's digest, and an executable an operator names is the
    operator's to vouch for.
    """
    from skulk.provisioning.audio_cpp_speech import (
        AUDIO_CPP_SPEECH_SOURCE_RELEASE,
        AUDIO_CPP_SPEECH_SOURCE_REVISION,
        speech_server_environment,
    )

    return _probe_audio_cpp_server(
        binary,
        revision_matches=lambda printed: len(printed) >= 7
        and AUDIO_CPP_SPEECH_SOURCE_REVISION.startswith(printed),
        revision_mismatch_detail=(
            "audio.cpp source revision differs from the pinned "
            f"{AUDIO_CPP_SPEECH_SOURCE_RELEASE} speech build"
        ),
        environment=speech_server_environment(binary=Path(binary)),
    )


def _probe_audio_cpp_server(
    binary: str,
    *,
    revision_matches: Callable[[str], bool],
    revision_mismatch_detail: str,
    environment: Mapping[str, str] | None = None,
) -> AudioCppProbe:
    """Run one audio.cpp server's version and device probes against a pin."""
    env = dict(os.environ if environment is None else environment)
    if sys.platform == "win32":
        lib_dir = Path(binary).parent.parent / "lib"
        if lib_dir.is_dir():
            existing = env.get("PATH", "")
            env["PATH"] = (
                f"{lib_dir}{os.pathsep}{existing}" if existing else str(lib_dir)
            )
    try:
        version = subprocess.run(  # noqa: S603 - configured executable
            [binary, "--version"],
            capture_output=True,
            text=True,
            timeout=_LIST_DEVICES_TIMEOUT_SECONDS,
            env=env,
        )
        devices = subprocess.run(  # noqa: S603 - configured executable
            [binary, "--list-devices"],
            capture_output=True,
            text=True,
            timeout=max(30.0, _LIST_DEVICES_TIMEOUT_SECONDS),
            env=env,
        )
    except (OSError, subprocess.SubprocessError) as error:
        return AudioCppProbe(outcome="failed", detail=str(error)[:400])
    if version.returncode or devices.returncode:
        detail = (version.stderr + devices.stderr).strip() or "probe exited nonzero"
        if "error while loading shared libraries" in detail and any(
            library in detail
            for library in (
                "libcudart.so",
                "libcublas.so",
                "libcublasLt.so",
                "libnccl.so",
                "libcuda.so",
            )
        ):
            detail = (
                "audio.cpp CUDA loader failed; install the host CUDA 12 runtime, "
                "cuBLAS, and NCCL libraries: " + detail
            )
        return AudioCppProbe(outcome="failed", detail=detail[:400])
    revision = re.search(r"(?m)^git: ([0-9a-f]+)(?:\s|$)", version.stdout)
    if revision is None or not revision_matches(revision.group(1)):
        return AudioCppProbe(outcome="failed", detail=revision_mismatch_detail)
    compiled = {
        token.strip().lower()
        for line in version.stdout.splitlines()
        if line.startswith("backends:")
        for token in line.removeprefix("backends:").split(",")
    }
    observed = {
        compute
        for prefix in cast(
            "list[str]", _AUDIO_CPP_DEVICE_LINE.findall(devices.stdout + devices.stderr)
        )
        if (compute := _AUDIO_CPP_DEVICE_COMPUTES.get(prefix.upper())) is not None
    }
    computes = tuple(
        compute
        for compute in ("cpu", "metal", "vulkan", "cuda", "rocm")
        if compute in observed and (compute if compute != "rocm" else "hip") in compiled
    )
    if not computes:
        return AudioCppProbe(
            outcome="failed", detail="audio.cpp reported no usable compute device"
        )
    return AudioCppProbe(outcome="ready", computes=computes)


def _audio_cpp_speech_lanes(env: Mapping[str, str]) -> tuple[AudioCppSpeechLane, ...]:
    """Probe each configured audio.cpp speech server; none configured, none listed."""
    from skulk.provisioning.audio_cpp_speech import (
        AUDIO_CPP_SPEECH_VARIANTS,
        audio_cpp_speech_model_specs,
        bin_env_var_for_variant,
    )

    lanes: list[AudioCppSpeechLane] = []
    for variant in AUDIO_CPP_SPEECH_VARIANTS:
        binary = _binary_fact(bin_env_var_for_variant(variant), env)
        if binary.state == "not_configured":
            continue
        probe = AudioCppProbe()
        if binary.state == "ok":
            assert binary.configured_path is not None
            probe = probe_audio_cpp_speech(binary.configured_path)
            if probe.outcome == "ready":
                try:
                    audio_cpp_speech_model_specs(
                        Path(binary.configured_path), environ=env
                    )
                except (OSError, RuntimeError) as error:
                    probe = AudioCppProbe(outcome="failed", detail=str(error)[:400])
        lanes.append(AudioCppSpeechLane(variant=variant, binary=binary, probe=probe))
    return tuple(lanes)


def _nvidia_gpu_facts(nvml: NvmlLike | None) -> tuple[GpuDeviceFact, ...]:
    """Observe every NVIDIA device NVML can enumerate (full-detection path)."""
    if nvml is None:
        return ()
    try:
        count = nvml.nvmlDeviceGetCount()
    except Exception:  # noqa: BLE001 - NVML error means "no observed devices"
        return ()
    facts: list[GpuDeviceFact] = []
    for index in range(count):
        name = "Unknown"
        vram_total: int | None = None
        capability: str | None = None
        try:
            handle = nvml.nvmlDeviceGetHandleByIndex(index)
        except Exception:  # noqa: BLE001 - device-level degradation
            # Enumeration still proves a device exists. Keep its unknown class
            # so a different qualified GPU cannot hide this unavailable device.
            facts.append(
                GpuDeviceFact(vendor="nvidia", index=index, detection_source="nvml")
            )
            continue
        try:
            raw = nvml.nvmlDeviceGetName(handle)
            name = raw.decode() if isinstance(raw, bytes) else raw
        except Exception:  # noqa: BLE001 - per-field degradation
            pass
        try:
            memory = cast("_MemoryInfoLike", nvml.nvmlDeviceGetMemoryInfo(handle))
            vram_total = int(memory.total)
        except Exception:  # noqa: BLE001
            pass
        try:
            major, minor = nvml.nvmlDeviceGetCudaComputeCapability(handle)
            capability = f"{int(major)}.{int(minor)}"
        except Exception:  # noqa: BLE001
            pass
        facts.append(
            GpuDeviceFact(
                vendor="nvidia",
                name=name,
                index=index,
                detection_source="nvml",
                vram_total_bytes=vram_total,
                compute_capability=capability,
            )
        )
    return tuple(facts)


def nvidia_device_visibly_present() -> bool:
    """Whether an NVIDIA device is visible without NVML (presence-only evidence).

    The driver's proc node and device nodes are direct evidence. ``nvidia-smi``
    merely being on PATH is not (CUDA toolkit images run without a GPU, and
    CPU dev boxes carry the tools): it counts only when it actually runs and
    lists a device, so a GPU-less toolkit box cannot fabricate a presence fact
    and cascade into false conflicts or a GPU engine download.
    """
    if any(path.exists() for path in _NVIDIA_PRESENCE_PATHS):
        return True
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        return False
    try:
        completed = subprocess.run(  # noqa: S603 - fixed, known-safe command
            [nvidia_smi, "-L"], capture_output=True, text=True, timeout=10
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return completed.returncode == 0 and "GPU" in completed.stdout


def _read_sysfs_int(path: Path) -> int | None:
    """Read a single integer from a sysfs file, or ``None`` if unavailable."""
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return None


def _amd_pci_device_id(device: Path) -> str | None:
    """Read the stable AMD PCI chip identity without relying on marketing names."""
    try:
        vendor = int((device / "vendor").read_text().strip(), 16)
        chip = int((device / "device").read_text().strip(), 16)
    except (OSError, ValueError):
        return None
    if vendor != 0x1002 or not 0 <= chip <= 0xFFFF:
        return None
    return f"{vendor:04x}:{chip:04x}"


def _amd_gpu_architecture(device: Path, kfd_root: Path) -> str | None:
    """Read an unambiguous kernel ISA target for this PCI chip without a vendor SDK.

    KFD's gfx_target_version describes instruction compatibility; graphics IP
    revision and marketing names do not. Missing/ambiguous facts stay unknown.
    """
    identity = _amd_pci_device_id(device)
    if identity is None:
        return None
    chip = int(identity.split(":")[1], 16)
    targets: set[str] = set()
    try:
        properties_paths = sorted(kfd_root.glob("[0-9]*/properties"))
    except OSError:
        return None
    for properties in properties_paths:
        try:
            values = {
                parts[0]: int(parts[1], 0)
                for line in properties.read_text().splitlines()
                if len(parts := line.split()) == 2
            }
        except (OSError, ValueError):
            continue
        version = values.get("gfx_target_version", 0)
        if (
            values.get("vendor_id") != 0x1002
            or values.get("device_id") != chip
            or version <= 0
        ):
            continue
        major, remainder = divmod(version, 10000)
        minor, stepping = divmod(remainder, 100)
        if 0 < major < 100 and minor < 16 and stepping < 16:
            targets.add(f"gfx{major}{minor:x}{stepping:x}")
    return next(iter(targets)) if len(targets) == 1 else None


def _amd_gpu_facts(
    drm_root: Path, kfd_root: Path = _KFD_ROOT
) -> tuple[GpuDeviceFact, ...]:
    """Observe every amdgpu render device under ``drm_root`` (passive sysfs)."""
    try:
        candidates = sorted(drm_root.glob("card[0-9]*/device"))
    except OSError:
        return ()
    facts: list[GpuDeviceFact] = []
    for device in candidates:
        if not (device / "gpu_busy_percent").is_file():
            # Non-amdgpu DRM entries (e.g. an Intel iGPU) must not consume a
            # vendor-local index.
            continue
        facts.append(
            GpuDeviceFact(
                vendor="amd",
                name="AMD GPU",
                index=len(facts),
                detection_source="amdgpu_sysfs",
                vram_total_bytes=_read_sysfs_int(device / "mem_info_vram_total"),
                gtt_total_bytes=_read_sysfs_int(device / "mem_info_gtt_total"),
                pci_device_id=_amd_pci_device_id(device),
                gpu_architecture=_amd_gpu_architecture(device, kfd_root),
            )
        )
    return tuple(facts)


def _intel_gpu_facts(drm_root: Path) -> tuple[GpuDeviceFact, ...]:
    """Observe Intel DRM devices without inferring unmeasured GPU memory.

    Both discrete and integrated GPUs enumerate here. Actual package requirements
    and the native Vulkan device probe determine engine availability.
    """
    facts: list[GpuDeviceFact] = []
    for device in sorted(drm_root.glob("card[0-9]*/device")):
        try:
            vendor = (device / "vendor").read_text().strip().lower()
            chip = int((device / "device").read_text().strip(), 16)
        except (OSError, ValueError):
            continue
        if vendor != "0x8086" or not 0 <= chip <= 0xFFFF:
            continue
        facts.append(
            GpuDeviceFact(
                vendor="intel",
                name="Intel GPU",
                index=len(facts),
                detection_source="intel_drm_sysfs",
                pci_device_id=f"8086:{chip:04x}",
            )
        )
    return tuple(facts)


_WINDOWS_EXECUTABLE_SUFFIXES = (".exe", ".cmd", ".bat", ".com")


def _is_host_executable(path: str) -> bool:
    """Return whether ``path`` is executable by ``subprocess`` on this host OS.

    Windows' ``os.access(..., os.X_OK)`` returns ``True`` for every existing
    file regardless of extension, so non-executable files are distinguished by
    ``PATHEXT`` executable suffixes there.
    """
    if os.name == "nt":
        return Path(path).suffix.lower() in _WINDOWS_EXECUTABLE_SUFFIXES
    return os.access(path, os.X_OK)


def _binary_fact(env_var: str, env: Mapping[str, str]) -> EngineBinaryFact:
    """Classify one engine-binary declaration into an :class:`EngineBinaryFact`."""
    configured = env.get(env_var, "").strip()
    if not configured:
        return EngineBinaryFact(env_var=env_var)
    state: EngineBinaryState
    if not os.path.isfile(configured):
        state = "missing"
    elif not _is_host_executable(configured):
        state = "not_executable"
    else:
        state = "ok"
    return EngineBinaryFact(env_var=env_var, configured_path=configured, state=state)


def parse_list_devices_output(output: str) -> tuple[str, ...]:
    """Parse ``llama-server --list-devices`` output into compute backends.

    Returns the deduplicated compute backends (``cuda``/``vulkan``/``rocm``,
    and ``metal`` from the macOS build's ``MTL`` devices) that the binary
    reported at least one device for, in first-seen order. CPU device lines
    are deliberately not mapped: CPU is the implicit floor.
    """
    computes: list[str] = []
    for line in output.splitlines():
        match = _DEVICE_LINE.match(line)
        if match is None:
            continue
        compute = _DEVICE_PREFIX_TO_COMPUTE.get(match.group(1).lower())
        if compute is not None and compute not in computes:
            computes.append(compute)
    return tuple(computes)


def probe_llama_server_devices(binary: str) -> LlamaServerDeviceProbe:
    """Ask a llama-server binary which devices its build can drive.

    Runs ``<binary> --list-devices`` under a hard timeout. The flag exits
    nonzero with a specific invalid-argument error on builds that predate it
    (``unsupported``, which derivation treats as evidence-free and falls back
    to weaker sources); crashes, timeouts, and launch failures are ``failed``,
    which derivation treats as a broken binary and disables the engine with a
    loud ``invalid_engine_binary`` conflict rather than advertising capability
    the binary cannot deliver.
    """
    probe_env = os.environ.copy()
    if sys.platform == "win32":
        bin_dir = str(Path(binary).resolve().parent)
        existing_path = probe_env.get("PATH", "")
        probe_env["PATH"] = (
            f"{bin_dir}{os.pathsep}{existing_path}" if existing_path else bin_dir
        )
    try:
        completed = subprocess.run(  # noqa: S603 - operator-configured binary
            [binary, "--list-devices"],
            capture_output=True,
            text=True,
            timeout=_LIST_DEVICES_TIMEOUT_SECONDS,
            env=probe_env,
        )
    except subprocess.TimeoutExpired:
        return LlamaServerDeviceProbe(
            outcome="failed",
            detail=f"--list-devices timed out after {_LIST_DEVICES_TIMEOUT_SECONDS:.0f}s",
        )
    except OSError as error:
        return LlamaServerDeviceProbe(outcome="failed", detail=str(error))
    output = completed.stdout + "\n" + completed.stderr
    if completed.returncode != 0:
        # Old builds reject the flag with a specific "invalid/unknown
        # argument" usage error naming it; anything else (driver fault,
        # missing shared library, loader errors that happen to echo the
        # command line) is a failure, which derivation treats as a broken
        # binary rather than falling back to vendor inference.
        lowered = output.lower()
        if (
            "invalid argument: --list-devices" in lowered
            or "unknown argument: --list-devices" in lowered
        ):
            return LlamaServerDeviceProbe(outcome="unsupported")
        detail = output.strip().splitlines()[-1] if output.strip() else ""
        return LlamaServerDeviceProbe(
            outcome="failed", detail=f"exit {completed.returncode}: {detail}"[:200]
        )
    return LlamaServerDeviceProbe(
        outcome="devices", computes=parse_list_devices_output(output)
    )


def gather_node_facts(
    *,
    env: Mapping[str, str] | None = None,
    nvml: NvmlLike | None = None,
    drm_root: Path = _DRM_ROOT,
    kfd_root: Path = _KFD_ROOT,
    dxgi_adapters: Sequence[DxgiAdapterReading] | None = None,
    platform: str | None = None,
    nvidia_presence: bool | None = None,
) -> NodeFacts:
    """Gather one complete :class:`NodeFacts` record for this node.

    Args:
        env: Environment mapping to read declarations from (injected in tests;
            defaults to the process environment).
        nvml: An initialized NVML surface, or ``None`` to load the real one.
        drm_root: The drm sysfs root to scan for amdgpu devices.
        kfd_root: Passive KFD topology root for observed AMD ISA requirements.
        dxgi_adapters: Enumerated Windows DXGI adapters (injected in tests;
            defaults to querying ``dxgi.dll`` on Windows).
        platform: ``sys.platform`` override for tests.
        nvidia_presence: Override for the NVML-less NVIDIA presence check
            (injected in tests; defaults to probing the real filesystem).

    Returns:
        The observed-and-declared record. Never raises: every failing source
        degrades to its "not observed" form.
    """
    # Env var names live in skulk.shared.backends (the vocabulary module);
    # imported here at call time because backends' probe entry point delegates
    # back into this package (function-level import on both sides keeps the
    # module graph acyclic).
    from skulk.shared.backends import (
        AUDIO_CPP_BACKENDS_ENV,
        AUDIO_CPP_BIN_ENV,
        AUDIO_CPP_CUDA_BIN_ENV,
        AUDIO_CPP_VULKAN_BIN_ENV,
        COMFY_BACKENDS_ENV,
        COMFY_BIN_ENV,
        COMFY_ROOT_ENV,
        LLAMA_CPP_BACKENDS_ENV,
        LLAMA_SERVER_BACKENDS_ENV,
        LLAMA_SERVER_BIN_ENV,
        RPC_SERVER_BIN_ENV,
        TEST_VIDEO_ENGINE_ENV,
        VLLM_BACKENDS_ENV,
        VLLM_BIN_ENV,
    )

    env = env if env is not None else os.environ
    platform = platform if platform is not None else sys.platform

    pynvml_importable = False
    try:
        import pynvml  # noqa: F401  # pyright: ignore[reportMissingImports, reportUnusedImport]

        pynvml_importable = True
    except Exception as error:  # noqa: BLE001 - never-raises contract: a broken
        # install must degrade to "not importable", not crash the probe.
        logger.debug(f"pynvml not importable: {error}")

    gpus: list[GpuDeviceFact] = []
    if platform == "darwin":
        gpus.append(
            GpuDeviceFact(
                vendor="apple",
                name=observe_apple_chip() or "Apple GPU",
                detection_source="apple_platform",
            )
        )
    elif platform == "win32":
        nvml_surface = nvml if nvml is not None else load_nvml()
        nvidia = _nvidia_gpu_facts(nvml_surface)
        adapters = dxgi_adapters if dxgi_adapters is not None else read_dxgi_adapters()
        combined = dxgi_gpu_facts(adapters, nvidia_from_nvml=nvidia)
        visibly_present = (
            nvidia_presence
            if nvidia_presence is not None
            else nvidia_device_visibly_present()
        )
        if not any(gpu.vendor == "nvidia" for gpu in combined) and visibly_present:
            gpus.append(
                GpuDeviceFact(vendor="nvidia", detection_source="nvidia_device_node")
            )
        gpus.extend(combined)
    else:
        nvml_surface = nvml if nvml is not None else load_nvml()
        nvidia = _nvidia_gpu_facts(nvml_surface)
        visibly_present = (
            nvidia_presence
            if nvidia_presence is not None
            else nvidia_device_visibly_present()
        )
        if not nvidia and visibly_present:
            # Presence-only evidence: the hardware is there but the node cannot
            # learn its name or VRAM (#612's degraded state, made visible).
            nvidia = (
                GpuDeviceFact(vendor="nvidia", detection_source="nvidia_device_node"),
            )
        gpus.extend(nvidia)
        gpus.extend(_amd_gpu_facts(drm_root, kfd_root))
        gpus.extend(_intel_gpu_facts(drm_root))

    llama_cpp_importable, llama_cpp_gpu_offload = probe_llama_cpp(env)

    mlx_audio_importable = probe_mlx_audio(env) if platform == "darwin" else False

    llama_server_binary = _binary_fact(LLAMA_SERVER_BIN_ENV, env)
    vllm_binary = _binary_fact(VLLM_BIN_ENV, env)
    rpc_binary = _binary_fact(RPC_SERVER_BIN_ENV, env)

    declared_llama_cpp = env.get(LLAMA_CPP_BACKENDS_ENV)
    declared_llama_server = env.get(LLAMA_SERVER_BACKENDS_ENV)
    declared_vllm = env.get(VLLM_BACKENDS_ENV)
    comfy_binary = _binary_fact(COMFY_BIN_ENV, env)
    from skulk.provisioning.mlx_video import installed_video_runtime

    video_build: str | None = None
    if platform == "darwin":
        try:
            installed_video = installed_video_runtime()
            if installed_video is not None:
                video_build = installed_video[1]
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            logger.debug(f"native video runtime is unavailable: {error}")
    from skulk.provisioning.stable_diffusion_cpp import BINARY_ENV, probe_native_image

    native_image_binary = _binary_fact(BINARY_ENV, env)
    native_image_probe = StableDiffusionCppProbe()
    if native_image_binary.state == "ok":
        assert native_image_binary.configured_path is not None
        try:
            observed = probe_native_image(Path(native_image_binary.configured_path))
            native_image_probe = StableDiffusionCppProbe(
                outcome="ready",
                build_identity=observed.build_identity,
                model_families=observed.model_families,
                devices=observed.devices,
                computes=observed.computes,
            )
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            native_image_probe = StableDiffusionCppProbe(
                outcome="failed", detail=str(error)[:400]
            )
    comfy_root = env.get(COMFY_ROOT_ENV, "").strip() or None
    comfy_root_state: Literal["not_configured", "missing", "ok"] = "not_configured"
    if comfy_root is not None:
        comfy_root_state = (
            "ok" if os.path.isfile(os.path.join(comfy_root, "main.py")) else "missing"
        )
    declared_comfy = env.get(COMFY_BACKENDS_ENV)
    audio_cpp_binary = _binary_fact(AUDIO_CPP_BIN_ENV, env)
    audio_cpp_probe = AudioCppProbe()
    if audio_cpp_binary.state == "ok":
        assert audio_cpp_binary.configured_path is not None
        audio_cpp_probe = probe_audio_cpp(audio_cpp_binary.configured_path)
        if audio_cpp_probe.outcome == "ready":
            from skulk.provisioning.audio_cpp import audio_cpp_model_specs

            try:
                audio_cpp_model_specs(
                    Path(audio_cpp_binary.configured_path), environ=env
                )
            except (OSError, RuntimeError) as error:
                audio_cpp_probe = AudioCppProbe(
                    outcome="failed", detail=str(error)[:400]
                )
    audio_cpp_vulkan_binary = _binary_fact(AUDIO_CPP_VULKAN_BIN_ENV, env)
    audio_cpp_vulkan_probe = AudioCppProbe()
    if audio_cpp_vulkan_binary.state == "ok":
        assert audio_cpp_vulkan_binary.configured_path is not None
        audio_cpp_vulkan_probe = probe_audio_cpp(
            audio_cpp_vulkan_binary.configured_path
        )
        if audio_cpp_vulkan_probe.outcome == "ready":
            from skulk.provisioning.audio_cpp import audio_cpp_model_specs

            try:
                audio_cpp_model_specs(
                    Path(audio_cpp_vulkan_binary.configured_path), environ=env
                )
            except (OSError, RuntimeError) as error:
                audio_cpp_vulkan_probe = AudioCppProbe(
                    outcome="failed", detail=str(error)[:400]
                )
    audio_cpp_cuda_binary = _binary_fact(AUDIO_CPP_CUDA_BIN_ENV, env)
    audio_cpp_cuda_probe = AudioCppProbe()
    if audio_cpp_cuda_binary.state == "ok":
        assert audio_cpp_cuda_binary.configured_path is not None
        audio_cpp_cuda_probe = probe_audio_cpp(audio_cpp_cuda_binary.configured_path)
        if audio_cpp_cuda_probe.outcome == "ready":
            from skulk.provisioning.audio_cpp import audio_cpp_model_specs

            try:
                audio_cpp_model_specs(
                    Path(audio_cpp_cuda_binary.configured_path), environ=env
                )
            except (OSError, RuntimeError) as error:
                audio_cpp_cuda_probe = AudioCppProbe(
                    outcome="failed", detail=str(error)[:400]
                )
    audio_cpp_speech_lanes = _audio_cpp_speech_lanes(env)
    test_video_engine = env.get(TEST_VIDEO_ENGINE_ENV, "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )

    # Probe the binary's own device list only when there is a usable binary
    # and no SERVER-specific declaration answers the question. A llama.cpp
    # declaration deliberately does NOT suppress the probe: it describes the
    # in-process binding's build, not this binary, and using it to skip the
    # probe would let e.g. a CUDA llama-cpp declaration mask a managed Vulkan
    # server build that cannot actually drive the GPU (PR #615 review).
    device_probe = LlamaServerDeviceProbe()
    declaration_answers = bool((declared_llama_server or "").strip())
    if llama_server_binary.state == "ok" and not declaration_answers:
        assert llama_server_binary.configured_path is not None
        device_probe = probe_llama_server_devices(llama_server_binary.configured_path)

    return NodeFacts(
        platform=platform,
        gpus=tuple(gpus),
        pynvml_importable=pynvml_importable,
        llama_cpp_importable=llama_cpp_importable,
        llama_cpp_gpu_offload=llama_cpp_gpu_offload,
        mlx_audio_importable=mlx_audio_importable,
        llama_server_binary=llama_server_binary,
        vllm_binary=vllm_binary,
        rpc_server_binary=rpc_binary,
        llama_server_device_probe=device_probe,
        declared_llama_cpp_backends=declared_llama_cpp,
        declared_llama_server_backends=declared_llama_server,
        declared_vllm_backends=declared_vllm,
        test_video_engine=test_video_engine,
        comfy_binary=comfy_binary,
        mlx_video_build_identity=video_build,
        stable_diffusion_cpp_binary=native_image_binary,
        stable_diffusion_cpp_probe=native_image_probe,
        comfy_root=comfy_root,
        comfy_root_state=comfy_root_state,
        declared_comfy_backends=declared_comfy,
        audio_cpp_binary=audio_cpp_binary,
        audio_cpp_probe=audio_cpp_probe,
        audio_cpp_vulkan_binary=audio_cpp_vulkan_binary,
        audio_cpp_vulkan_probe=audio_cpp_vulkan_probe,
        audio_cpp_cuda_binary=audio_cpp_cuda_binary,
        audio_cpp_cuda_probe=audio_cpp_cuda_probe,
        declared_audio_cpp_backends=env.get(AUDIO_CPP_BACKENDS_ENV),
        audio_cpp_speech_lanes=audio_cpp_speech_lanes,
    )
