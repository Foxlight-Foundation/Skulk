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
      because that figure says nothing about what it can serve.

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
    if amd.unified_memory is not True and amd_dedicated > nvidia_dedicated:
        return "amd"
    return "nvidia"


_logged_choice: tuple[str, str, str] | None = None


def _log_choice_once(
    amd: AcceleratorMetrics, nvidia: AcceleratorMetrics, chosen: ReportedVendor
) -> None:
    """Say once per process which of two GPUs the node reports, and why it matters."""
    global _logged_choice
    key = (amd.name or "AMD GPU", nvidia.name or "NVIDIA GPU", chosen)
    if _logged_choice == key:
        return
    _logged_choice = key
    reported = key[1] if chosen == "nvidia" else key[0]
    logger.info(
        f"this node has two GPUs ({key[0]} and {key[1]}); it reports {reported} "
        "as its accelerator and admits GPU models against that device's memory"
    )


def reported_amd_gpu_device() -> Path | None:
    """Return the amdgpu device this node reports, or ``None`` to report NVIDIA.

    ``None`` means the caller uses NVML device 0 when one exists, exactly the
    fallthrough every caller already has for a node without an AMD device.
    A failing NVML read counts as "no NVIDIA card", so a node never loses its
    AMD accelerator to a driver problem on a second GPU.
    """
    pinned = nvidia_gpu.preferred_telemetry_vendor()
    if pinned == "nvidia":
        # The operator's pin holds even when no AMD device would compete.
        return None
    device = linux_gpu.find_amd_gpu_device()
    if device is None or pinned == "amd":
        return device
    nvml = nvidia_gpu.load_nvml()
    if nvml is None or not nvidia_gpu.has_nvidia_gpu(nvml):
        return device
    try:
        amd = linux_gpu.read_accelerator_metrics(device)
        nvidia = nvidia_gpu.read_accelerator_metrics(nvml)
    except Exception as error:  # noqa: BLE001 - keep the AMD device on any read fault
        logger.debug(f"could not compare this node's GPUs ({error}); reporting AMD")
        return device
    chosen = choose_reported_vendor(amd, nvidia, pinned)
    if chosen is not None:
        _log_choice_once(amd, nvidia, chosen)
    return device if chosen == "amd" else None
