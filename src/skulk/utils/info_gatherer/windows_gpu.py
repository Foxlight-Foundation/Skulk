"""Passive Windows GPU and system-identity normalization via DXGI and Registry.

Windows exposes every display and compute adapter through ``dxgi.dll``
(``IDXGIFactory1::EnumAdapters1`` and ``IDXGIAdapter3::QueryVideoMemoryInfo``).
Unlike vendor SDKs, DXGI ships in ``System32`` on every Windows 10/11 install,
covers NVIDIA, AMD, and Intel adapters uniformly, and reads kernel WDDM memory
budgets passively in microseconds without touching a shader or command queue.

Crucially, ``IDXGIAdapter3::QueryVideoMemoryInfo`` distinguishes discrete PCIe
VRAM from unified host-RAM adapters (Intel iGPUs, AMD Ryzen APUs) without
heuristics on adapter-RAM size:

- A **discrete PCIe GPU** has two WDDM memory segment groups: ``LOCAL``
  (on-card GDDR VRAM, ``DedicatedVideoMemory``) and ``NON_LOCAL`` (host system
  RAM mapped across PCIe, ``non_local_budget_bytes > 0``).
- A **unified-memory GPU** shares one physical host-RAM pool with the CPU:
  WDDM reports its shared budget in ``LOCAL`` and ``non_local_budget_bytes == 0``
  (even when ``DedicatedVideoMemory`` carries a nominal 128 MiB or 512 MiB
  BIOS/WDDM compatibility aperture).

Keeping this normalization module pure and free of Windows-only imports lets
every classification branch run in unit tests on macOS and Linux; the thin COM
and ``winreg`` calls live in :mod:`skulk.utils.info_gatherer._dxgi_windows`.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, final

import psutil

from skulk.shared.types.node_facts import GpuDeviceFact, GpuVendor
from skulk.shared.types.profiling import (
    AcceleratorMetrics,
    SystemPerformanceProfile,
)

if sys.platform == "win32":
    from skulk.utils.info_gatherer import _dxgi_windows as _windows

DXGI_ADAPTER_FLAG_SOFTWARE: Final = 0x2
"""``DXGI_ADAPTER_FLAG_SOFTWARE`` bit set on software/WARP renderers."""

MICROSOFT_PCI_VENDOR_ID: Final = 0x1414
"""Microsoft PCI vendor ID used by the Basic Render / WARP adapter."""

_PCI_VENDOR_TO_GPU_VENDOR: Final[dict[int, GpuVendor]] = {
    0x10DE: "nvidia",
    0x1002: "amd",
    0x8086: "intel",
}


@final
@dataclass(frozen=True)
class DxgiAdapterReading:
    """Raw passive reading for one DXGI adapter enumerated from WDDM."""

    description: str
    vendor_id: int
    device_id: int
    flags: int
    dedicated_video_memory_bytes: int
    shared_system_memory_bytes: int
    local_budget_bytes: int | None = None
    local_usage_bytes: int | None = None
    non_local_budget_bytes: int | None = None
    dedicated_usage_bytes: int | None = None


@final
@dataclass(frozen=True)
class WindowsSystemRegistry:
    """Static Windows OS and hardware strings read from ``HKEY_LOCAL_MACHINE``."""

    product_name: str = ""
    display_version: str = ""
    current_build_number: str = ""
    update_build_revision: int | None = None
    processor_name: str = ""
    system_manufacturer: str = ""
    system_product_name: str = ""
    base_board_product: str = ""


def is_software_dxgi_adapter(adapter: DxgiAdapterReading) -> bool:
    """Return whether ``adapter`` is a software/WARP renderer rather than hardware."""
    return (
        bool(adapter.flags & DXGI_ADAPTER_FLAG_SOFTWARE)
        or adapter.vendor_id == MICROSOFT_PCI_VENDOR_ID
    )


def dxgi_vendor(vendor_id: int) -> GpuVendor | None:
    """Map a PCI vendor ID to Skulk's :data:`GpuVendor` vocabulary, if supported."""
    return _PCI_VENDOR_TO_GPU_VENDOR.get(vendor_id)


def dxgi_pci_device_id(adapter: DxgiAdapterReading) -> str | None:
    """Format an adapter's PCI ``vendor:device`` hex pair when both fit 16 bits."""
    if 0 <= adapter.vendor_id <= 0xFFFF and 0 <= adapter.device_id <= 0xFFFF:
        return f"{adapter.vendor_id:04x}:{adapter.device_id:04x}"
    return None


def is_unified_dxgi_adapter(adapter: DxgiAdapterReading) -> bool:
    """Return whether ``adapter`` draws from unified host RAM instead of discrete VRAM.

    WDDM 2.0+ exposes ``NON_LOCAL`` video-memory budget only when a separate
    host-RAM segment exists across a bus (discrete GPUs); on unified-memory
    iGPUs and APUs ``non_local_budget_bytes`` is zero even when the driver
    reports a small compatibility ``DedicatedVideoMemory`` aperture. When
    ``IDXGIAdapter3`` budget info is absent, only zero dedicated video memory
    proves unified memory.
    """
    if adapter.non_local_budget_bytes is not None:
        return adapter.non_local_budget_bytes == 0 or (
            adapter.dedicated_video_memory_bytes <= 0
        )
    return adapter.dedicated_video_memory_bytes <= 0


def dxgi_gpu_facts(
    adapters: Sequence[DxgiAdapterReading],
    *,
    nvidia_from_nvml: Sequence[GpuDeviceFact] = (),
) -> tuple[GpuDeviceFact, ...]:
    """Convert raw DXGI adapter readings into :class:`GpuDeviceFact` entries.

    When NVML already enumerated NVIDIA GPUs (``nvidia_from_nvml`` non-empty),
    NVML remains authoritative for NVIDIA devices because it provides SM
    ``compute_capability``; matching DXGI entries enrich missing
    ``pci_device_id`` values in order instead of duplicating the NVIDIA cards.
    When NVML is unavailable, DXGI still surfaces hardware NVIDIA adapters with
    their device name, discrete VRAM, and PCI ID.

    Args:
        adapters: Enumerated DXGI adapters in adapter-index order.
        nvidia_from_nvml: NVIDIA GPU facts already collected via NVML, if any.

    Returns:
        Combined GPU facts across NVIDIA, AMD, and Intel hardware adapters.
    """
    nvidia_dxgi: list[DxgiAdapterReading] = []
    other_facts: list[GpuDeviceFact] = []
    vendor_counts: dict[GpuVendor, int] = {}

    for adapter in adapters:
        if is_software_dxgi_adapter(adapter):
            continue
        vendor = dxgi_vendor(adapter.vendor_id)
        if vendor is None:
            continue
        if vendor == "nvidia" and nvidia_from_nvml:
            nvidia_dxgi.append(adapter)
            continue
        index = vendor_counts.get(vendor, 0)
        vendor_counts[vendor] = index + 1
        unified = is_unified_dxgi_adapter(adapter)
        name = adapter.description.strip() or f"{vendor.upper()} GPU"
        vram_total = (
            adapter.dedicated_video_memory_bytes
            if not unified and adapter.dedicated_video_memory_bytes > 0
            else None
        )
        gtt_total = (
            adapter.shared_system_memory_bytes
            if unified and adapter.shared_system_memory_bytes > 0
            else None
        )
        other_facts.append(
            GpuDeviceFact(
                vendor=vendor,
                name=name,
                index=index,
                detection_source="dxgi",
                vram_total_bytes=vram_total,
                gtt_total_bytes=gtt_total,
                pci_device_id=dxgi_pci_device_id(adapter),
            )
        )

    enriched_nvidia: list[GpuDeviceFact] = []
    for position, fact in enumerate(nvidia_from_nvml):
        if fact.pci_device_id is None and position < len(nvidia_dxgi):
            pci_id = dxgi_pci_device_id(nvidia_dxgi[position])
            if pci_id is not None:
                fact = fact.model_copy(update={"pci_device_id": pci_id})
        enriched_nvidia.append(fact)

    return (*enriched_nvidia, *other_facts)


def select_primary_dxgi_adapter(
    adapters: Sequence[DxgiAdapterReading],
    *,
    preferred_vendor: str | None = None,
) -> DxgiAdapterReading | None:
    """Pick the primary hardware DXGI adapter for node-level telemetry.

    Prefers an operator-pinned ``SKULK_GPU_TELEMETRY_VENDOR`` match first, then
    discrete GPUs ahead of unified-memory iGPUs so a mixed laptop/desktop
    reports its dedicated accelerator rather than its display iGPU.

    Args:
        adapters: Enumerated DXGI adapters.
        preferred_vendor: Optional lowercase vendor override (``nvidia``/``amd``/``intel``).

    Returns:
        The chosen hardware adapter, or ``None`` when only software adapters exist.
    """
    hardware = [
        adapter
        for adapter in adapters
        if not is_software_dxgi_adapter(adapter)
        and dxgi_vendor(adapter.vendor_id) is not None
    ]
    if not hardware:
        return None
    normalized_preference = (preferred_vendor or "").strip().lower()
    if normalized_preference:
        matching = [
            adapter
            for adapter in hardware
            if dxgi_vendor(adapter.vendor_id) == normalized_preference
        ]
        if matching:
            hardware = matching
    discrete = [adapter for adapter in hardware if not is_unified_dxgi_adapter(adapter)]
    return discrete[0] if discrete else hardware[0]


def dxgi_accelerator_metrics(adapter: DxgiAdapterReading) -> AcceleratorMetrics:
    """Normalize one hardware :class:`DxgiAdapterReading` into :class:`AcceleratorMetrics`.

    Discrete GPUs report ``vram_total_bytes`` and adapter-wide ``vram_used_bytes``
    (from WDDM ``\\GPU Adapter Memory(*)\\Dedicated Usage`` matched by LUID, with
    a conservative fallback to WDDM's remaining ``LOCAL`` ``Budget`` when PDH
    counters are unavailable, because ``IDXGIAdapter3::QueryVideoMemoryInfo``
    ``CurrentUsage`` is process-local). If neither device-wide usage nor a WDDM
    budget is available, ``vram_total_bytes`` is left ``None`` rather than
    treating an unmeasured card as completely empty. Unified-memory iGPUs and
    APUs leave ``vram_total_bytes`` as ``None`` and set ``unified_memory=True``
    so placement budgets live host system RAM (``MemoryUsage``).
    """
    vendor = dxgi_vendor(adapter.vendor_id) or "unknown"
    name = adapter.description.strip() or "Unknown"
    unified = is_unified_dxgi_adapter(adapter)
    if unified:
        addressable = (
            adapter.local_budget_bytes
            if adapter.local_budget_bytes and adapter.local_budget_bytes > 0
            else adapter.shared_system_memory_bytes
            if adapter.shared_system_memory_bytes > 0
            else None
        )
        return AcceleratorMetrics(
            vendor=vendor,
            name=name,
            unified_memory=True,
            gtt_total_bytes=(
                adapter.shared_system_memory_bytes
                if adapter.shared_system_memory_bytes > 0
                else None
            ),
            addressable_memory_bytes=addressable,
        )
    dedicated_total = (
        adapter.dedicated_video_memory_bytes
        if adapter.dedicated_video_memory_bytes > 0
        else None
    )
    process_usage = max(0, adapter.local_usage_bytes or 0)
    if dedicated_total is None:
        return AcceleratorMetrics(
            vendor=vendor,
            name=name,
            unified_memory=False,
        )
    if adapter.dedicated_usage_bytes is not None:
        used_bytes: int | None = min(
            dedicated_total, max(adapter.dedicated_usage_bytes, process_usage)
        )
    elif adapter.local_budget_bytes is not None and adapter.local_budget_bytes > 0:
        remaining_budget = max(0, adapter.local_budget_bytes - process_usage)
        used_bytes = max(process_usage, max(0, dedicated_total - remaining_budget))
    else:
        return AcceleratorMetrics(
            vendor=vendor,
            name=name,
            unified_memory=False,
        )
    return AcceleratorMetrics(
        vendor=vendor,
        name=name,
        unified_memory=False,
        vram_total_bytes=dedicated_total,
        vram_used_bytes=used_bytes,
    )


def read_dxgi_system_profile(
    adapters: Sequence[DxgiAdapterReading],
    *,
    preferred_vendor: str | None = None,
) -> SystemPerformanceProfile | None:
    """Build a :class:`SystemPerformanceProfile` from DXGI adapters and CPU load."""
    selected = select_primary_dxgi_adapter(adapters, preferred_vendor=preferred_vendor)
    if selected is None:
        return None
    return SystemPerformanceProfile(
        pcpu_usage=psutil.cpu_percent(interval=None) / 100.0,
        accelerator=dxgi_accelerator_metrics(selected),
    )


def format_windows_os_version(registry: WindowsSystemRegistry) -> str:
    """Format a human-readable Windows version string from registry fields.

    Windows 11 retains ``ProductName = "Windows 10 ..."`` in
    ``HKLM\\SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion`` for backwards
    compatibility; builds ``>= 22000`` are Windows 11.
    """
    product = registry.product_name.strip()
    build_text = registry.current_build_number.strip()
    if (
        product.startswith("Windows 10")
        and build_text.isdigit()
        and int(build_text) >= 22000
    ):
        product = "Windows 11" + product.removeprefix("Windows 10")
    display_version = registry.display_version.strip()
    if product and display_version and display_version not in product:
        return f"{product} {display_version}"
    return product or "Windows"


def format_windows_os_build(registry: WindowsSystemRegistry) -> str:
    """Format Windows ``<build>.<ubr>`` (e.g. ``26200.9974``) or ``Unknown``."""
    build_text = registry.current_build_number.strip()
    if not build_text:
        return "Unknown"
    if (
        registry.update_build_revision is not None
        and registry.update_build_revision >= 0
    ):
        return f"{build_text}.{registry.update_build_revision}"
    return build_text


def read_dxgi_adapters() -> tuple[DxgiAdapterReading, ...]:
    """Enumerate DXGI adapters on Windows, or return ``()`` elsewhere / on error."""
    if sys.platform != "win32":
        return ()
    return _windows.query_dxgi_adapters()


def read_windows_system_registry() -> WindowsSystemRegistry:
    """Read static Windows OS and hardware registry strings, or empty off-Windows."""
    if sys.platform != "win32":
        return WindowsSystemRegistry()
    return _windows.read_windows_registry_strings()


def preferred_gpu_telemetry_vendor() -> str | None:
    """Return ``SKULK_GPU_TELEMETRY_VENDOR`` normalized to lowercase, when set."""
    raw = os.environ.get("SKULK_GPU_TELEMETRY_VENDOR", "").strip().lower()
    return raw or None
