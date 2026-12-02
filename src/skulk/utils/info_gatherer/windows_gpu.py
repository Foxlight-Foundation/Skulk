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

import math
import os
import re
import sys
from collections.abc import Mapping, Sequence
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
    utilization_percent: float | None = None
    power_watts: float | None = None
    temperature_celsius: float | None = None


@final
@dataclass(frozen=True)
class WindowsGpuTelemetrySnapshot:
    """Point-in-time DXGI adapter readings paired with host EMI/RAPL power."""

    adapters: tuple[DxgiAdapterReading, ...] = ()
    system_power_watts: float | None = None


PDH_CSTATUS_VALID_DATA: Final = 0x00000000
"""Win32 ``PDH_CSTATUS_VALID_DATA`` status for an unchanged valid counter item."""

PDH_CSTATUS_NEW_DATA: Final = 0x00000001
"""Win32 ``PDH_CSTATUS_NEW_DATA`` status when a valid counter value changed."""

ZES_POWER_DOMAIN_CARD: Final = 1
"""Level Zero Sysman ``zes_power_domain_t::ZES_POWER_DOMAIN_CARD``."""

ZES_POWER_DOMAIN_PACKAGE: Final = 2
"""Level Zero Sysman ``zes_power_domain_t::ZES_POWER_DOMAIN_PACKAGE``."""

ZES_TEMP_SENSORS_GPU: Final = 1
"""Level Zero Sysman ``zes_temp_sensors_t::ZES_TEMP_SENSORS_GPU``."""

ADL_PMLOG_TEMPERATURE_EDGE: Final = 8
"""AMD ADL Overdrive8 ``ADL_PMLOG_TEMPERATURE_EDGE`` sensor index (°C)."""

ADL_PMLOG_ASIC_POWER: Final = 23
"""AMD ADL Overdrive8 ``ADL_PMLOG_ASIC_POWER`` sensor index (W)."""

ADL_PMLOG_TEMPERATURE_GFX: Final = 28
"""AMD ADL Overdrive8 ``ADL_PMLOG_TEMPERATURE_GFX`` sensor index (°C)."""

ADL_PMLOG_TEMPERATURE_SOC: Final = 29
"""AMD ADL Overdrive8 ``ADL_PMLOG_TEMPERATURE_SOC`` sensor index (°C)."""

ADL_PMLOG_GFX_POWER: Final = 30
"""AMD ADL Overdrive8 ``ADL_PMLOG_GFX_POWER`` sensor index (W)."""

ADL_PMLOG_BOARD_POWER: Final = 73
"""AMD ADL Overdrive8 ``ADL_PMLOG_BOARD_POWER`` sensor index (W)."""

_AMD_PNP_DEV_PATTERN: Final = re.compile(
    r"VEN_1002&DEV_([0-9A-Fa-f]{4})", re.IGNORECASE
)


def is_valid_pdh_counter_status(status: int) -> bool:
    """Return whether a Win32 PDH ``FmtValue.CStatus`` code carries valid data.

    PDH marks valid samples with either ``PDH_CSTATUS_VALID_DATA`` (``0``) or
    ``PDH_CSTATUS_NEW_DATA`` (``1``) when the sample differs from the previous
    collection; rejecting ``NEW_DATA`` would drop changed VRAM, utilization, and
    power readings.
    """
    return (status & 0xFFFFFFFF) in (PDH_CSTATUS_VALID_DATA, PDH_CSTATUS_NEW_DATA)


def select_sysman_gpu_temp_sensor_handles(
    sensor_entries: Sequence[tuple[int, int]],
) -> tuple[int, ...]:
    """Retain only ``ZES_TEMP_SENSORS_GPU`` handles from Sysman sensors.

    Sysman enumerates memory (``2``), board (``6``), and voltage-regulator
    (``8``) sensors alongside GPU die sensors; retaining non-GPU sensors could
    misreport a hotter VRM or GDDR sensor as GPU die temperature.
    """
    return tuple(
        handle
        for handle, sensor_type in sensor_entries
        if handle and sensor_type == ZES_TEMP_SENSORS_GPU
    )


def select_sysman_power_domain_handles(
    *,
    explicit_card_handle: int | None,
    domain_entries: Sequence[tuple[int, bool, int]],
) -> tuple[int | None, int | None]:
    """Select ``(card_power_handle, package_power_handle)`` from Sysman domains.

    Args:
        explicit_card_handle: Handle returned by ``zesDeviceGetCardPowerDomain``,
            when supported by the driver and device.
        domain_entries: ``(handle, on_subdevice, domain_enum)`` tuples inspected
            via ``zesPowerGetProperties`` + ``zes_power_ext_properties_t``.

    Returns:
        ``(card_handle, package_handle)`` restricted to root (non-subdevice)
        domains so discrete cards never report package-only power as board power
        and unified SoCs use only verified ``ZES_POWER_DOMAIN_PACKAGE`` domains.
    """
    card_handle = explicit_card_handle if explicit_card_handle else None
    package_handle: int | None = None
    for handle, on_subdevice, domain in domain_entries:
        if not handle or on_subdevice:
            continue
        if card_handle is None and domain == ZES_POWER_DOMAIN_CARD:
            card_handle = handle
        elif package_handle is None and domain == ZES_POWER_DOMAIN_PACKAGE:
            package_handle = handle
    return card_handle, package_handle


def parse_amd_adl_pci_device_id(*identifiers: str) -> int | None:
    """Extract the 16-bit PCI device ID from AMD ADL PnP or UDID strings."""
    for raw in identifiers:
        if not raw:
            continue
        match = _AMD_PNP_DEV_PATTERN.search(raw)
        if match is not None:
            return int(match.group(1), 16)
    return None


def deduplicate_amd_adl_adapters(
    entries: Sequence[tuple[int, int, int, int, bool, bool, int | None]],
) -> tuple[tuple[int, tuple[int, int, int], int | None], ...]:
    """Collapse multi-head ADL logical adapters into unique physical AMD GPUs.

    ADL enumerates one logical ``AdapterInfo`` entry per display head sharing the
    same PCI ``(bus, device, function)``. Existing adapters are grouped by PCI
    location in enumeration order, preferring an active ``is_present`` head while
    retaining headless compute GPUs (``is_exist=True, is_present=False``).
    """
    by_bdf: dict[tuple[int, int, int], tuple[int, bool, int | None]] = {}
    for (
        adapter_index,
        bus_number,
        device_number,
        function_number,
        is_exist,
        is_present,
        pci_device_id,
    ) in entries:
        if not is_exist or adapter_index < 0 or bus_number < 0:
            continue
        bdf = (bus_number, device_number, function_number)
        existing = by_bdf.get(bdf)
        if existing is None:
            by_bdf[bdf] = (adapter_index, is_present, pci_device_id)
        else:
            prev_idx, prev_present, prev_dev = existing
            chosen_idx = (
                adapter_index if (is_present and not prev_present) else prev_idx
            )
            chosen_present = prev_present or is_present
            chosen_dev = prev_dev if prev_dev is not None else pci_device_id
            by_bdf[bdf] = (chosen_idx, chosen_present, chosen_dev)
    return tuple(
        (idx, bdf, dev_id) for bdf, (idx, _present, dev_id) in by_bdf.items()
    )


def match_amd_adl_adapter_indices(
    dxgi_adapters: Sequence[tuple[int, tuple[int, int, int] | None]],
    adl_adapters: Sequence[tuple[int, tuple[int, int, int], int | None]],
) -> tuple[int | None, ...]:
    """Match DXGI AMD ``(device_id, pci_bdf)`` entries 1-to-1 against ADL adapters.

    Matches by exact physical PCI ``(bus, device, function)`` whenever available
    (from ``D3DKMTOpenAdapterFromLuid`` + ``KMTQAITYPE_ADAPTERADDRESS``), so
    multiple identical Radeon cards never swap metrics when DXGI's desktop-primary
    ordering differs from PCI bus order. When PCI BDF is unavailable (``None``),
    falls back to ``device_id`` only when unambiguous (single unclaimed DXGI and
    single unclaimed ADL entry for that ``device_id``), leaving ambiguous
    multi-identical-GPU matches ``None``.
    """
    claimed: set[int] = set()
    matched: list[int | None] = [None] * len(dxgi_adapters)

    # Pass 1: exact physical PCI (bus, device, function) match.
    for dxgi_pos, (dxgi_dev, dxgi_bdf) in enumerate(dxgi_adapters):
        if dxgi_bdf is None:
            continue
        for adl_pos, (adl_index, adl_bdf, adl_dev) in enumerate(adl_adapters):
            if adl_pos in claimed:
                continue
            if adl_bdf == dxgi_bdf and (adl_dev is None or adl_dev == dxgi_dev):
                claimed.add(adl_pos)
                matched[dxgi_pos] = adl_index
                break

    # Pass 2: unambiguous fallback only for DXGI entries lacking PCI BDF.
    unclaimed_dxgi_without_bdf = [
        pos
        for pos, (_dev, bdf) in enumerate(dxgi_adapters)
        if bdf is None and matched[pos] is None
    ]
    for dxgi_pos in unclaimed_dxgi_without_bdf:
        dxgi_dev, _ = dxgi_adapters[dxgi_pos]
        same_dev_dxgi = sum(
            1
            for other_pos in unclaimed_dxgi_without_bdf
            if matched[other_pos] is None and dxgi_adapters[other_pos][0] == dxgi_dev
        )
        if same_dev_dxgi != 1:
            continue
        candidate_adl_positions = [
            adl_pos
            for adl_pos, (_adl_idx, _adl_bdf, adl_dev) in enumerate(adl_adapters)
            if adl_pos not in claimed and adl_dev == dxgi_dev
        ]
        if len(candidate_adl_positions) == 1:
            chosen_pos = candidate_adl_positions[0]
            claimed.add(chosen_pos)
            matched[dxgi_pos] = adl_adapters[chosen_pos][0]

    remaining_dxgi = [
        pos for pos in unclaimed_dxgi_without_bdf if matched[pos] is None
    ]
    remaining_untyped_adl = [
        adl_pos
        for adl_pos, (_adl_idx, _adl_bdf, adl_dev) in enumerate(adl_adapters)
        if adl_pos not in claimed and adl_dev is None
    ]
    if len(remaining_dxgi) == 1 and len(remaining_untyped_adl) == 1:
        chosen_pos = remaining_untyped_adl[0]
        claimed.add(chosen_pos)
        matched[remaining_dxgi[0]] = adl_adapters[chosen_pos][0]

    return tuple(matched)


def extract_amd_pmlog_metrics(
    sensors: Mapping[int, tuple[bool, int]],
    *,
    is_unified: bool,
) -> tuple[float | None, float | None]:
    """Extract ``(temperature_celsius, power_watts)`` from ADL Overdrive8 PMLog sensors.

    Discrete Radeon GPUs prefer ``ADL_PMLOG_BOARD_POWER`` (total card power) with
    fallback to ``ADL_PMLOG_ASIC_POWER``; unified Ryzen APUs read only graphics
    rails (``ADL_PMLOG_GFX_POWER`` or ``ADL_PMLOG_ASIC_POWER``) and also allow
    ``ADL_PMLOG_TEMPERATURE_SOC`` when edge/GFX sensors are absent.
    """
    temp_candidates = (
        (
            ADL_PMLOG_TEMPERATURE_EDGE,
            ADL_PMLOG_TEMPERATURE_GFX,
            ADL_PMLOG_TEMPERATURE_SOC,
        )
        if is_unified
        else (ADL_PMLOG_TEMPERATURE_EDGE, ADL_PMLOG_TEMPERATURE_GFX)
    )
    power_candidates = (
        (ADL_PMLOG_GFX_POWER, ADL_PMLOG_ASIC_POWER)
        if is_unified
        else (ADL_PMLOG_BOARD_POWER, ADL_PMLOG_ASIC_POWER)
    )

    temp_c: float | None = None
    for sensor_id in temp_candidates:
        entry = sensors.get(sensor_id)
        if entry is None:
            continue
        supported, raw_value = entry
        if supported and 0 < raw_value < 150:
            temp_c = float(raw_value)
            break

    power_w: float | None = None
    for sensor_id in power_candidates:
        entry = sensors.get(sensor_id)
        if entry is None:
            continue
        supported, raw_value = entry
        if supported and 0 < raw_value <= 2000:
            power_w = float(raw_value)
            break

    return temp_c, power_w


def normalize_amd_overdrive_millidegrees(raw_millidegrees: int) -> float | None:
    """Convert OverdriveN / Overdrive6 millidegrees Celsius into validated °C."""
    celsius = raw_millidegrees / 1000.0
    if math.isfinite(celsius) and 0.0 < celsius < 150.0:
        return celsius
    return None


def normalize_amd_overdrive6_q8_watts(raw_q8_watts: int) -> float | None:
    """Convert Overdrive6 8-fractional-bit fixed-point power into validated Watts."""
    watts = raw_q8_watts / 256.0
    if math.isfinite(watts) and 0.0 < watts <= 2000.0:
        return watts
    return None


_PDH_GPU_ENGINE_INSTANCE_PATTERN: Final = re.compile(
    r"^pid_\d+_luid_0x([0-9a-fA-F]+)_0x([0-9a-fA-F]+)_phys_(\d+)_eng_(\d+)_engtype_"
)
_RAPL_PKG_PATTERN: Final = re.compile(r"^rapl_package\d+_pkg$", re.IGNORECASE)
_RAPL_DRAM_PATTERN: Final = re.compile(r"^rapl_package\d+_dram$", re.IGNORECASE)
_RAPL_PP1_PATTERN: Final = re.compile(r"^rapl_package\d+_pp1$", re.IGNORECASE)
_RAPL_ANY_SUBRAIL_PATTERN: Final = re.compile(
    r"^rapl_package\d+_pp\d+$", re.IGNORECASE
)


def aggregate_pdh_gpu_engine_utilization(
    samples: Sequence[tuple[str, float]],
) -> dict[tuple[int, int], float]:
    """Aggregate WDDM ``\\GPU Engine(*)\\Utilization Percentage`` per adapter LUID.

    Multiple processes share a hardware engine ``(phys, eng)``, so per-PID
    percentages on the same hardware engine are summed and clamped to ``100.0``.
    Across distinct hardware engines on one adapter (3D, Compute, Copy, Video),
    overall adapter utilization follows Windows Task Manager semantics by taking
    the busiest engine ``max(...)`` in ``[0.0, 100.0]``.
    """
    by_engine: dict[tuple[int, int, int, int], float] = {}
    for instance_name, raw_percent in samples:
        if not math.isfinite(raw_percent) or raw_percent < 0.0:
            continue
        match = _PDH_GPU_ENGINE_INSTANCE_PATTERN.match(instance_name)
        if match is None:
            continue
        high = int(match.group(1), 16) & 0xFFFFFFFF
        low = int(match.group(2), 16) & 0xFFFFFFFF
        phys = int(match.group(3))
        eng = int(match.group(4))
        key = (high, low, phys, eng)
        by_engine[key] = min(100.0, by_engine.get(key, 0.0) + raw_percent)

    by_luid: dict[tuple[int, int], float] = {}
    for (high, low, _phys, _eng), engine_util in by_engine.items():
        luid = (high, low)
        if engine_util > by_luid.get(luid, -1.0):
            by_luid[luid] = engine_util
    return by_luid


def aggregate_pdh_energy_meter_watts(
    samples: Sequence[tuple[str, float]],
) -> tuple[float | None, float | None]:
    """Aggregate Windows EMI ``\\Energy Meter(*)\\Power`` (mW) into ``(system_w, igpu_w)``.

    On Intel/AMD RAPL systems Windows exposes ``RAPL_Package<N>_PKG`` (which
    already encloses CPU ``PP0`` and iGPU ``PP1``), ``RAPL_Package<N>_DRAM``, and
    sometimes ``_Total = 0``. Summing ``PKG + DRAM`` avoids both the zero
    ``_Total`` pitfall and double-counting ``PP0``/``PP1`` on top of ``PKG``.
    On non-RAPL EMI providers, prefers a positive ``_Total`` and otherwise sums
    positive non-subrail meters.
    """
    saw_rapl_pkg = False
    pkg_mw = 0.0
    dram_mw = 0.0
    pp1_mw = 0.0
    total_entry_mw = 0.0
    other_mw = 0.0

    for raw_name, raw_mw in samples:
        if not math.isfinite(raw_mw) or raw_mw < 0.0:
            continue
        name = raw_name.strip()
        if not name:
            continue
        if _RAPL_PKG_PATTERN.match(name):
            saw_rapl_pkg = True
            pkg_mw += raw_mw
        elif _RAPL_DRAM_PATTERN.match(name):
            dram_mw += raw_mw
        elif _RAPL_PP1_PATTERN.match(name):
            pp1_mw += raw_mw
        elif _RAPL_ANY_SUBRAIL_PATTERN.match(name):
            continue
        elif name.lower() == "_total":
            total_entry_mw = raw_mw
        else:
            other_mw += raw_mw

    igpu_watts = (pp1_mw / 1000.0) if pp1_mw > 0.0 else None
    if saw_rapl_pkg:
        combined_mw = pkg_mw + dram_mw
        return ((combined_mw / 1000.0) if combined_mw > 0.0 else None), igpu_watts
    if total_entry_mw > 0.0:
        return total_entry_mw / 1000.0, igpu_watts
    if other_mw > 0.0:
        return other_mw / 1000.0, igpu_watts
    return None, igpu_watts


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
    utilization_ratio = (
        min(max(adapter.utilization_percent / 100.0, 0.0), 1.0)
        if adapter.utilization_percent is not None
        and math.isfinite(adapter.utilization_percent)
        else None
    )
    power_watts = (
        adapter.power_watts
        if adapter.power_watts is not None
        and math.isfinite(adapter.power_watts)
        and adapter.power_watts > 0.0
        else None
    )
    temperature_celsius = (
        adapter.temperature_celsius
        if adapter.temperature_celsius is not None
        and math.isfinite(adapter.temperature_celsius)
        and adapter.temperature_celsius > 0.0
        else None
    )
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
            utilization_ratio=utilization_ratio,
            unified_memory=True,
            gtt_total_bytes=(
                adapter.shared_system_memory_bytes
                if adapter.shared_system_memory_bytes > 0
                else None
            ),
            addressable_memory_bytes=addressable,
            power_watts=power_watts,
            temperature_celsius=temperature_celsius,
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
            utilization_ratio=utilization_ratio,
            unified_memory=False,
            power_watts=power_watts,
            temperature_celsius=temperature_celsius,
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
            utilization_ratio=utilization_ratio,
            unified_memory=False,
            power_watts=power_watts,
            temperature_celsius=temperature_celsius,
        )
    return AcceleratorMetrics(
        vendor=vendor,
        name=name,
        utilization_ratio=utilization_ratio,
        unified_memory=False,
        vram_total_bytes=dedicated_total,
        vram_used_bytes=used_bytes,
        power_watts=power_watts,
        temperature_celsius=temperature_celsius,
    )


def read_dxgi_system_profile(
    adapters: Sequence[DxgiAdapterReading],
    *,
    preferred_vendor: str | None = None,
    system_power_watts: float | None = None,
) -> SystemPerformanceProfile | None:
    """Build a :class:`SystemPerformanceProfile` from DXGI adapters, PDH, and CPU load."""
    selected = select_primary_dxgi_adapter(adapters, preferred_vendor=preferred_vendor)
    if selected is None:
        return None
    accelerator = dxgi_accelerator_metrics(selected)
    # Unified-memory SoCs share one package rail between CPU, memory controller,
    # and iGPU (matching mactop's whole-SoC sys_power), whereas a discrete PCIe
    # GPU draws outside CPU RAPL and reports only its own measured board power.
    if is_unified_dxgi_adapter(selected):
        effective_sys_power = (
            system_power_watts
            if system_power_watts is not None
            and math.isfinite(system_power_watts)
            and system_power_watts > 0.0
            else accelerator.power_watts
        )
    else:
        effective_sys_power = accelerator.power_watts
    return SystemPerformanceProfile(
        gpu_usage=(accelerator.utilization_ratio * 100.0)
        if accelerator.utilization_ratio is not None
        else 0.0,
        temp=accelerator.temperature_celsius
        if accelerator.temperature_celsius is not None
        else 0.0,
        sys_power=effective_sys_power if effective_sys_power is not None else 0.0,
        pcpu_usage=psutil.cpu_percent(interval=None) / 100.0,
        accelerator=accelerator,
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


@final
class WindowsGpuTelemetrySampler:
    """Stateful passive Windows GPU + RAPL telemetry sampler.

    Holds a persistent Win32 PDH query and optional Intel Level Zero Sysman
    handles across poll ticks so rate counters (``\\GPU Engine(*)\\Utilization Percentage``
    and ``\\Energy Meter(*)\\Power``) and energy counters yield live deltas
    without sleeping inside every poll. Off-Windows, every method is a safe no-op.
    """

    def __init__(self) -> None:
        self._impl = (
            _windows.WindowsPdhAndDxgiSampler() if sys.platform == "win32" else None
        )

    def prime(self) -> tuple[DxgiAdapterReading, ...]:
        """Collect initial rate-counter baselines and return enumerated DXGI adapters."""
        if self._impl is None:
            return ()
        return self._impl.prime()

    def sample(self) -> WindowsGpuTelemetrySnapshot:
        """Collect one DXGI + PDH + Sysman telemetry snapshot."""
        if self._impl is None:
            return WindowsGpuTelemetrySnapshot()
        return self._impl.sample()

    def close(self) -> None:
        """Release any open native PDH handles."""
        if self._impl is not None:
            self._impl.close()
