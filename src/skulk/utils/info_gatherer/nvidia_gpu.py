"""NVIDIA GPU telemetry via NVML, normalized at the collector boundary
(:class:`~skulk.shared.types.profiling.AcceleratorMetrics`).

Sibling of the AMD sysfs collector (``linux_gpu.py``): passive reads only,
one normalization point, and the node simply reports no accelerator when
NVML is unavailable. NVML queries are the vendor-supported passive
interface (the same one ``nvidia-smi`` uses); they never collide with
compute work the way the historical macOS IOGPUFamily poller did.

The ``nvidia-ml-py`` binding (imported as ``pynvml``) is a platform-conditional
HARD dependency on Linux (#614: nothing optional may be load-bearing -- its
absence used to silently cap served context and drop hardware attribution,
#612). It is inert without an NVIDIA driver, so non-NVIDIA Linux nodes pay only
kilobytes; macOS installs never pull it. The import stays guarded so a broken
or hand-pruned environment degrades to "no NVIDIA telemetry" with the facts
layer raising the loud ``gpu_detection_degraded`` conflict. All NVML access
goes through the small :class:`NvmlLike` surface so tests inject a fake and
never need a GPU.
"""

from __future__ import annotations

import ctypes
import os
from functools import cache
from typing import Callable, Protocol, cast, final

import psutil
from loguru import logger

from skulk.shared.types.profiling import (
    AcceleratorMetrics,
    SystemPerformanceProfile,
)


class NvmlLike(Protocol):
    """The slice of NVML this collector touches (see nvidia-ml-py)."""

    def nvmlInit(self) -> None: ...  # noqa: N802 - NVML's own naming
    def nvmlDeviceGetCount(self) -> int: ...  # noqa: N802
    def nvmlDeviceGetHandleByIndex(self, index: int) -> object: ...  # noqa: N802
    def nvmlDeviceGetName(self, handle: object) -> str | bytes: ...  # noqa: N802
    def nvmlDeviceGetUtilizationRates(self, handle: object) -> object: ...  # noqa: N802
    def nvmlDeviceGetMemoryInfo(self, handle: object) -> object: ...  # noqa: N802
    def nvmlDeviceGetPowerUsage(self, handle: object) -> int: ...  # noqa: N802
    def nvmlDeviceGetTemperature(self, handle: object, sensor: int) -> int: ...  # noqa: N802
    def nvmlDeviceGetClockInfo(self, handle: object, clock: int) -> int: ...  # noqa: N802
    def nvmlDeviceGetCudaComputeCapability(  # noqa: N802
        self, handle: object
    ) -> tuple[int, int]: ...


#: Mixed-GPU hosts (e.g. AMD iGPU + NVIDIA dGPU): single-adapter telemetry
#: must pick one. Linux chooses in ``linux_accelerator`` (a discrete NVIDIA
#: card ahead of AMD integrated graphics) and Windows in
#: ``select_primary_dxgi_adapter``; neither needs this variable. It remains
#: as an operator's pin for a machine where the automatic choice is not the
#: one wanted.
GPU_TELEMETRY_VENDOR_ENV = "SKULK_GPU_TELEMETRY_VENDOR"


def preferred_telemetry_vendor() -> str | None:
    """Return the operator's ``SKULK_GPU_TELEMETRY_VENDOR`` pin, lowercase, if set."""
    return os.environ.get(GPU_TELEMETRY_VENDOR_ENV, "").strip().lower() or None


def prefer_nvidia_telemetry() -> bool:
    """True when the operator pins GPU telemetry to the NVIDIA adapter."""
    return preferred_telemetry_vendor() == "nvidia"


#: NVML constants used below (values fixed by the NVML ABI; duplicated so the
#: fake in tests does not need the real module).
_NVML_TEMPERATURE_GPU = 0
_NVML_CLOCK_SM = 1


def _as_nvml(module: object) -> NvmlLike:
    """Treat the stub-less pynvml module as the NvmlLike protocol surface."""
    return cast(NvmlLike, module)


@cache
def load_nvml() -> NvmlLike | None:
    """Import and initialize NVML; ``None`` when absent or driverless.

    Memoized (including the ``None`` case): callers like the worker shard-fit
    guard run per runner spawn, and NVML should initialize at most once per
    process. Installing pynvml later requires a process restart to notice,
    the same contract as any import-time capability.

    Absence is the normal case on every non-NVIDIA node and is logged at
    debug only; an installed-but-failing NVML (driver mismatch) logs a
    warning once so a CUDA operator notices missing telemetry.
    """
    try:
        import pynvml  # pyright: ignore[reportMissingImports]
    except Exception as error:  # noqa: BLE001 - a broken install (not just an
        # absent one) must degrade to "no NVIDIA telemetry", matching the
        # facts probe's never-raises contract and this module's docstring.
        logger.debug(f"pynvml not importable ({error}); no NVIDIA telemetry")
        return None
    nvml = _as_nvml(pynvml)
    try:
        nvml.nvmlInit()
    except Exception as exc:  # noqa: BLE001 - any NVML failure means "no telemetry"
        logger.warning(f"NVML present but failed to initialize: {exc}")
        return None
    return nvml


def has_nvidia_gpu(nvml: NvmlLike) -> bool:
    """True when at least one NVML device exists."""
    try:
        return nvml.nvmlDeviceGetCount() > 0
    except Exception:  # noqa: BLE001 - treat NVML errors as "no GPU"
        return False


def _name_of(nvml: NvmlLike, handle: object) -> str:
    raw = nvml.nvmlDeviceGetName(handle)
    return raw.decode() if isinstance(raw, bytes) else raw


def read_nvidia_device_name(nvml: NvmlLike) -> str | None:
    """Return the normalized name of NVML device 0 when it is available.

    This intentionally queries only the device handle and name. Static Linux
    identity collection uses it as a fallback on ARM systems whose
    ``/proc/cpuinfo`` omits the x86-style ``model name`` field, and should not
    pay for or depend on live utilization, memory, power, or thermal metrics.

    Args:
        nvml: Initialized NVML-compatible collector surface.

    Returns:
        A non-empty device name, or ``None`` when NVML cannot identify a device.
    """
    try:
        handle = nvml.nvmlDeviceGetHandleByIndex(0)
        name = _name_of(nvml, handle).strip()
    except Exception as exc:  # noqa: BLE001 - identity degrades independently
        logger.debug(f"NVML device-name query failed: {exc}")
        return None
    return name if name and name.casefold() != "unknown" else None


@final
class _MemoryInfoLike:
    total: int
    used: int


@final
class _UtilizationLike:
    gpu: int


def _compute_capability(
    nvml: NvmlLike, handle: object
) -> tuple[str | None, bool | None, bool | None]:
    """Read the CUDA compute capability and derive native FP4/FP8 support.

    Returns ``(capability, native_fp4, native_fp8)`` as
    ``("<major>.<minor>", bool, bool)`` or ``(None, None, None)`` when the query
    fails. Native-format support is a fixed function of the SM level: FP4 lands on
    Blackwell (sm100+, i.e. capability >= 10.0) and FP8 on Ada/Hopper (sm89/sm90,
    i.e. >= 8.9). Deriving at the collector boundary keeps the placement side free
    of per-architecture tables.
    """
    try:
        major, minor = nvml.nvmlDeviceGetCudaComputeCapability(handle)
    except Exception as exc:  # noqa: BLE001 - per-field degradation
        logger.debug(f"NVML compute-capability query failed: {exc}")
        return (None, None, None)
    capability = f"{int(major)}.{int(minor)}"
    version = (int(major), int(minor))
    return (capability, version >= (10, 0), version >= (8, 9))


def _cuda_memory_info() -> tuple[int, int] | None:
    """Read free and total device memory when GB10's NVML memory API is absent."""
    try:
        runtime = ctypes.CDLL("libcudart.so.12")
        available = ctypes.c_size_t()
        total = ctypes.c_size_t()
        status = cast(
            "int", runtime.cudaMemGetInfo(ctypes.byref(available), ctypes.byref(total))
        )
    except (OSError, AttributeError) as error:
        logger.debug(f"GB10 CUDA memory query unavailable: {error}")
        return None
    if status != 0 or total.value <= 0 or available.value > total.value:
        logger.debug(f"GB10 CUDA memory query returned invalid result: {status}")
        return None
    return available.value, total.value


def _host_memory_available() -> int | None:
    """Bytes the kernel can hand out now, reclaimable page cache included."""
    try:
        return int(psutil.virtual_memory().available)
    except Exception as exc:  # noqa: BLE001 - optional telemetry degrades independently
        logger.debug(f"host memory query failed: {exc}")
        return None


def read_accelerator_metrics(
    nvml: NvmlLike,
    *,
    cuda_memory_info: Callable[[], tuple[int, int] | None] = _cuda_memory_info,
    host_memory_available: Callable[[], int | None] = _host_memory_available,
) -> AcceleratorMetrics:
    """Read normalized metrics from NVML device 0.

    Every field degrades independently to its unmeasured form: one failing
    query (common across driver generations) must not blank the rest.
    Multi-GPU pods report device 0 for now, matching the single-accelerator
    shape of the AMD collector. A failing handle acquisition degrades to a
    vendor-stamped all-unmeasured profile instead of raising, keeping the
    per-field promise at the device level too.
    """
    try:
        handle = nvml.nvmlDeviceGetHandleByIndex(0)
    except Exception as exc:  # noqa: BLE001 - device-level degradation
        logger.debug(f"NVML handle acquisition failed: {exc}")
        return AcceleratorMetrics(vendor="nvidia")

    name = "Unknown"
    try:
        name = _name_of(nvml, handle)
    except Exception as exc:  # noqa: BLE001 - per-field degradation
        logger.debug(f"NVML name query failed: {exc}")

    utilization_ratio: float | None = None
    try:
        rates = cast(_UtilizationLike, nvml.nvmlDeviceGetUtilizationRates(handle))
        utilization_ratio = max(0.0, min(1.0, rates.gpu / 100.0))
    except Exception as exc:  # noqa: BLE001
        logger.debug(f"NVML utilization query failed: {exc}")

    compute_capability, native_fp4, native_fp8 = _compute_capability(nvml, handle)

    vram_total: int | None = None
    vram_used: int | None = None
    try:
        memory = cast(_MemoryInfoLike, nvml.nvmlDeviceGetMemoryInfo(handle))
        vram_total = int(memory.total)
        vram_used = int(memory.used)
    except Exception as exc:  # noqa: BLE001
        logger.debug(f"NVML memory query failed: {exc}")
    if (
        vram_total is None
        and name.startswith("NVIDIA GB10")
        and compute_capability == "12.1"
    ):
        # GB10 exposes one unified CPU/GPU pool but its current NVML driver
        # reports memory as unsupported. CUDA returns actual free capacity;
        # without it GPU placement wrongly treats this working device as 0 B.
        try:
            observed = cuda_memory_info()
        except Exception as error:  # noqa: BLE001 - optional telemetry degrades independently
            logger.debug(f"GB10 CUDA memory query failed: {error}")
            observed = None
        if observed is not None:
            available, vram_total = observed
            # CUDA leaves reclaimable page cache out of its free figure on this
            # shared pool, although the kernel returns that cache to any
            # allocation. Right after a model download the cache can fill most
            # of memory, and CUDA's figure alone refused models that fit.
            host_available = host_memory_available()
            if host_available is not None:
                available = max(available, min(host_available, vram_total))
            vram_used = vram_total - available

    power_watts: float | None = None
    try:
        power_watts = nvml.nvmlDeviceGetPowerUsage(handle) / 1000.0  # mW -> W
    except Exception as exc:  # noqa: BLE001
        logger.debug(f"NVML power query failed: {exc}")

    temperature_celsius: float | None = None
    try:
        temperature_celsius = float(
            nvml.nvmlDeviceGetTemperature(handle, _NVML_TEMPERATURE_GPU)
        )
    except Exception as exc:  # noqa: BLE001
        logger.debug(f"NVML temperature query failed: {exc}")

    clock_mhz: int | None = None
    try:
        clock_mhz = int(nvml.nvmlDeviceGetClockInfo(handle, _NVML_CLOCK_SM))
    except Exception as exc:  # noqa: BLE001
        logger.debug(f"NVML clock query failed: {exc}")

    return AcceleratorMetrics(
        vendor="nvidia",
        name=name,
        utilization_ratio=utilization_ratio,
        vram_total_bytes=vram_total,
        vram_used_bytes=vram_used,
        power_watts=power_watts,
        temperature_celsius=temperature_celsius,
        clock_mhz=clock_mhz,
        compute_capability=compute_capability,
        native_fp4=native_fp4,
        native_fp8=native_fp8,
    )


def read_system_profile(nvml: NvmlLike) -> SystemPerformanceProfile:
    """Build the node's system profile from NVML device 0.

    Fills BOTH the normalized ``accelerator`` block and the legacy scalar
    fields (``gpu_usage`` PERCENT 0-100, ``temp``, ``sys_power``) from the
    same readings, mirroring the AMD collector, so Mac-shaped readers (the
    topology GPU bar, the power sampler) show real values. CPU fields stay
    zero: the generic system collector owns them.
    """
    accelerator = read_accelerator_metrics(nvml)
    return SystemPerformanceProfile(
        gpu_usage=(accelerator.utilization_ratio * 100)
        if accelerator.utilization_ratio is not None
        else 0.0,
        temp=accelerator.temperature_celsius
        if accelerator.temperature_celsius is not None
        else 0.0,
        sys_power=accelerator.power_watts
        if accelerator.power_watts is not None
        else 0.0,
        accelerator=accelerator,
    )
