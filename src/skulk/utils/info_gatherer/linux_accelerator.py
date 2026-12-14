"""Which GPU a Linux node reports when it has more than one.

A node publishes one accelerator and admits GPU models against that one
device's memory. A PC with a recent AMD processor and an NVIDIA card has two
GPUs the kernel can see: the processor's integrated graphics (through
``amdgpu`` sysfs) and the card (through NVML). Reporting the integrated chip
left such a node unable to place any GPU model, because its half a gigabyte
of memory was taken for the node's GPU memory.

Every Linux caller that needs "the node's GPU" asks here, so telemetry and
the worker's memory guards cannot choose differently. Windows makes the same
choice in ``windows_gpu.select_primary_dxgi_adapter``.
"""

from pathlib import Path
from typing import Literal

from loguru import logger

from skulk.shared.types.profiling import AcceleratorMetrics

from . import linux_gpu, nvidia_gpu

ReportedVendor = Literal["amd", "nvidia"]
"""The vendor whose device a Linux node reports as its accelerator."""


def choose_reported_vendor(
    amd: AcceleratorMetrics | None,
    nvidia: AcceleratorMetrics | None,
    pinned_vendor: str | None = None,
) -> ReportedVendor | None:
    """Choose which observed GPU a node reports.

    The rule needs no configuration on the common machines:

    * one vendor present: that vendor;
    * both present: the NVIDIA card, unless the AMD device is a discrete card
      with more dedicated memory than the NVIDIA one. An AMD device known to
      share host memory (integrated graphics), or one whose kind the kernel
      does not state, never outranks an NVIDIA card on its mapped host memory,
      because that figure says nothing about what it can serve;
    * an NVIDIA device with no measured memory (NVML lists it and cannot read
      it) never displaces an AMD device: nothing can be sized against it, and
      the AMD GPU may be the one that serves.

    Args:
        amd: Metrics of the amdgpu device, or ``None`` when there is none.
        nvidia: Metrics of NVML device 0, or ``None`` when there is none.
        pinned_vendor: An operator's ``SKULK_GPU_TELEMETRY_VENDOR`` value. It
            wins when that vendor's device exists; it is never needed for the
            choice above.

    Returns:
        ``"amd"`` or ``"nvidia"``, or ``None`` when the node has neither.
    """
    if amd is None and nvidia is None:
        return None
    if nvidia is None:
        return "amd"
    if amd is None:
        return "nvidia"
    pinned = (pinned_vendor or "").strip().lower()
    if pinned == "amd":
        return "amd"
    if pinned == "nvidia":
        return "nvidia"
    amd_dedicated = amd.vram_total_bytes or 0
    nvidia_dedicated = nvidia.vram_total_bytes or 0
    if nvidia_dedicated <= 0:
        return "amd"
    if amd.unified_memory is not True and amd_dedicated > nvidia_dedicated:
        return "amd"
    return "nvidia"


_decided: dict[str, ReportedVendor] = {}
"""The choice made for each amdgpu device, kept for the life of the process.

Telemetry resolves its device once at startup while the worker's memory
guards ask again before every load. Deciding once keeps them on the same
device when a later reading differs (an NVML query that starts failing, a
card whose memory briefly reads as unmeasured): a worker that re-chose would
check a shard against a different GPU than the one placement sized it for.
"""


def _decide(device: Path, pinned: str | None) -> ReportedVendor:
    """Choose between this amdgpu device and NVML device 0, reading both once."""
    nvml = nvidia_gpu.load_nvml()
    if nvml is None or not nvidia_gpu.has_nvidia_gpu(nvml):
        return "amd"
    try:
        amd = linux_gpu.read_accelerator_metrics(device)
        # The NVML reader never raises: a device it cannot open comes back as
        # a profile with no measured memory, which the rule treats as absent.
        nvidia = nvidia_gpu.read_accelerator_metrics(nvml)
    except Exception as error:  # noqa: BLE001 - keep the AMD device on any read fault
        logger.debug(f"could not compare this node's GPUs ({error}); reporting AMD")
        return "amd"
    chosen = choose_reported_vendor(amd, nvidia, pinned) or "amd"
    amd_name, nvidia_name = amd.name or "AMD GPU", nvidia.name or "NVIDIA GPU"
    logger.info(
        f"this node has two GPUs ({amd_name} and {nvidia_name}); it reports "
        f"{nvidia_name if chosen == 'nvidia' else amd_name} as its accelerator "
        "and admits GPU models against that device's memory"
    )
    return chosen


def reported_amd_gpu_device() -> Path | None:
    """Return the amdgpu device this node reports, or ``None`` to report NVIDIA.

    ``None`` means the caller uses NVML device 0 when one exists, exactly the
    fallthrough every caller already has for a node without an AMD device.
    The choice for a device is made once per process (see ``_decided``); only
    an operator's pin, read on every call, overrides it.
    """
    pinned = nvidia_gpu.preferred_telemetry_vendor()
    if pinned == "nvidia":
        # The operator's pin holds even when no AMD device would compete.
        return None
    device = linux_gpu.find_amd_gpu_device()
    if device is None or pinned == "amd":
        return device
    key = str(device)
    chosen = _decided.get(key)
    if chosen is None:
        chosen = _decided[key] = _decide(device, pinned)
    return device if chosen == "amd" else None
