# pyright: reportPrivateUsage=false
"""Tests for Windows DXGI GPU normalization, OS/hardware identity, and Job Objects."""

from __future__ import annotations

import subprocess
import sys
import time

import psutil
import pytest

from skulk.shared.types.node_facts import GpuDeviceFact
from skulk.utils.info_gatherer.system_info import (
    _windows_model_and_chip,
    host_architecture,
)
from skulk.utils.info_gatherer.windows_gpu import (
    ADL_PMLOG_ASIC_POWER,
    ADL_PMLOG_BOARD_POWER,
    ADL_PMLOG_GFX_POWER,
    ADL_PMLOG_TEMPERATURE_EDGE,
    ADL_PMLOG_TEMPERATURE_GFX,
    ADL_PMLOG_TEMPERATURE_SOC,
    DXGI_ADAPTER_FLAG_SOFTWARE,
    MICROSOFT_PCI_VENDOR_ID,
    PDH_CSTATUS_NEW_DATA,
    PDH_CSTATUS_VALID_DATA,
    ZES_POWER_DOMAIN_CARD,
    ZES_POWER_DOMAIN_PACKAGE,
    ZES_TEMP_SENSORS_GPU,
    DxgiAdapterReading,
    WindowsGpuTelemetrySampler,
    WindowsSystemRegistry,
    aggregate_pdh_energy_meter_watts,
    aggregate_pdh_gpu_engine_utilization,
    deduplicate_amd_adl_adapters,
    dxgi_accelerator_metrics,
    dxgi_gpu_facts,
    extract_amd_pmlog_metrics,
    format_windows_os_build,
    format_windows_os_version,
    is_software_dxgi_adapter,
    is_unified_dxgi_adapter,
    is_valid_pdh_counter_status,
    match_amd_adl_adapter_indices,
    normalize_amd_overdrive6_q8_watts,
    normalize_amd_overdrive_millidegrees,
    parse_amd_adl_pci_device_id,
    read_dxgi_adapters,
    read_dxgi_system_profile,
    read_windows_system_registry,
    select_primary_dxgi_adapter,
    select_sysman_gpu_temp_sensor_handles,
    select_sysman_power_domain_handles,
)

# Exact empirical reading from Windows 11 Pro 25H2 on an Intel N150 mini-PC:
# WDDM reports a 128 MiB compatibility DedicatedVideoMemory aperture alongside
# SharedSystemMemory, with NON_LOCAL budget == 0 proving unified host memory.
INTEL_N150_DXGI = DxgiAdapterReading(
    description="Intel(R) Graphics",
    vendor_id=0x8086,
    device_id=0x46D4,
    flags=0,
    dedicated_video_memory_bytes=134_217_728,
    shared_system_memory_bytes=8_454_277_120,
    local_budget_bytes=7_763_127_808,
    local_usage_bytes=0,
    non_local_budget_bytes=0,
)

MICROSOFT_BASIC_RENDER = DxgiAdapterReading(
    description="Microsoft Basic Render Driver",
    vendor_id=MICROSOFT_PCI_VENDOR_ID,
    device_id=0x008C,
    flags=DXGI_ADAPTER_FLAG_SOFTWARE,
    dedicated_video_memory_bytes=0,
    shared_system_memory_bytes=8_454_277_120,
    local_budget_bytes=7_763_127_808,
    local_usage_bytes=0,
    non_local_budget_bytes=0,
)

DISCRETE_RTX_4070_DXGI = DxgiAdapterReading(
    description="NVIDIA GeForce RTX 4070",
    vendor_id=0x10DE,
    device_id=0x2786,
    flags=0,
    dedicated_video_memory_bytes=12 * 1024**3,
    shared_system_memory_bytes=16 * 1024**3,
    local_budget_bytes=11 * 1024**3,
    local_usage_bytes=512 * 1024**2,
    non_local_budget_bytes=15 * 1024**3,
)

DISCRETE_RX_7900_DXGI = DxgiAdapterReading(
    description="AMD Radeon RX 7900 XTX",
    vendor_id=0x1002,
    device_id=0x744C,
    flags=0,
    dedicated_video_memory_bytes=24 * 1024**3,
    shared_system_memory_bytes=16 * 1024**3,
    local_budget_bytes=23 * 1024**3,
    local_usage_bytes=0,
    non_local_budget_bytes=15 * 1024**3,
    dedicated_usage_bytes=6 * 1024**3,
)


def test_software_adapters_are_filtered_out() -> None:
    assert is_software_dxgi_adapter(MICROSOFT_BASIC_RENDER) is True
    assert is_software_dxgi_adapter(INTEL_N150_DXGI) is False
    assert dxgi_gpu_facts((MICROSOFT_BASIC_RENDER,)) == ()
    assert select_primary_dxgi_adapter((MICROSOFT_BASIC_RENDER,)) is None


def test_unified_igpu_is_distinguished_from_discrete_vram() -> None:
    assert is_unified_dxgi_adapter(INTEL_N150_DXGI) is True
    assert is_unified_dxgi_adapter(DISCRETE_RTX_4070_DXGI) is False

    igpu_metrics = dxgi_accelerator_metrics(INTEL_N150_DXGI)
    assert igpu_metrics.vendor == "intel"
    assert igpu_metrics.unified_memory is True
    # Unified iGPUs must leave vram_total_bytes unset so placement admits
    # against live host system RAM rather than a 128 MiB aperture or static half-RAM.
    assert igpu_metrics.vram_total_bytes is None
    assert igpu_metrics.gtt_total_bytes == 8_454_277_120
    assert igpu_metrics.addressable_memory_bytes == 7_763_127_808

    dgpu_metrics = dxgi_accelerator_metrics(DISCRETE_RX_7900_DXGI)
    assert dgpu_metrics.vendor == "amd"
    assert dgpu_metrics.unified_memory is False
    assert dgpu_metrics.vram_total_bytes == 24 * 1024**3
    # Uses adapter-wide dedicated_usage_bytes (6 GiB), not process-local local_usage_bytes (0).
    assert dgpu_metrics.vram_used_bytes == 6 * 1024**3


def test_discrete_dxgi_vram_usage_never_trusts_zero_process_local_usage_alone() -> None:
    # When PDH counters are unavailable (dedicated_usage_bytes=None), fall back
    # conservatively to WDDM's remaining LOCAL Budget rather than reporting
    # process-local CurrentUsage (0) as device-wide usage.
    budget_only = DxgiAdapterReading(
        description="AMD Radeon RX 7900 XTX",
        vendor_id=0x1002,
        device_id=0x744C,
        flags=0,
        dedicated_video_memory_bytes=24 * 1024**3,
        shared_system_memory_bytes=16 * 1024**3,
        local_budget_bytes=6 * 1024**3,
        local_usage_bytes=0,
        non_local_budget_bytes=15 * 1024**3,
        dedicated_usage_bytes=None,
    )
    budget_metrics = dxgi_accelerator_metrics(budget_only)
    assert budget_metrics.vram_total_bytes == 24 * 1024**3
    assert budget_metrics.vram_used_bytes == 18 * 1024**3

    # When neither PDH dedicated usage nor a WDDM budget is available, do not
    # advertise a discrete VRAM pool that would read as 100% empty.
    blind_discrete = DxgiAdapterReading(
        description="Intel(R) Arc(TM) A770 Graphics",
        vendor_id=0x8086,
        device_id=0x56A0,
        flags=0,
        dedicated_video_memory_bytes=16 * 1024**3,
        shared_system_memory_bytes=16 * 1024**3,
        local_budget_bytes=None,
        local_usage_bytes=0,
        non_local_budget_bytes=15 * 1024**3,
        dedicated_usage_bytes=None,
    )
    blind_metrics = dxgi_accelerator_metrics(blind_discrete)
    assert blind_metrics.vram_total_bytes is None
    assert blind_metrics.vram_used_bytes is None


def test_dxgi_enriches_nvml_pci_id_without_duplicating_nvidia_devices() -> None:
    nvml_fact = GpuDeviceFact(
        vendor="nvidia",
        name="NVIDIA GeForce RTX 4070",
        index=0,
        detection_source="nvml",
        vram_total_bytes=12 * 1024**3,
        compute_capability="8.9",
    )
    facts = dxgi_gpu_facts(
        (INTEL_N150_DXGI, DISCRETE_RTX_4070_DXGI, MICROSOFT_BASIC_RENDER),
        nvidia_from_nvml=(nvml_fact,),
    )
    assert len(facts) == 2
    assert facts[0].vendor == "nvidia"
    assert facts[0].detection_source == "nvml"
    assert facts[0].compute_capability == "8.9"
    assert facts[0].pci_device_id == "10de:2786"
    assert facts[1].vendor == "intel"
    assert facts[1].detection_source == "dxgi"
    assert facts[1].pci_device_id == "8086:46d4"
    assert facts[1].vram_total_bytes is None


def test_primary_adapter_prefers_discrete_gpu_and_honors_vendor_override() -> None:
    mixed = (INTEL_N150_DXGI, DISCRETE_RX_7900_DXGI, MICROSOFT_BASIC_RENDER)
    assert select_primary_dxgi_adapter(mixed) == DISCRETE_RX_7900_DXGI
    assert (
        select_primary_dxgi_adapter(mixed, preferred_vendor="intel") == INTEL_N150_DXGI
    )


def test_windows_os_and_hardware_identity_formatting() -> None:
    registry = WindowsSystemRegistry(
        product_name="Windows 10 Pro",
        display_version="25H2",
        current_build_number="26200",
        update_build_revision=9974,
        processor_name="Intel(R) N150",
        system_manufacturer="YXK",
        system_product_name="S25 ultra",
        base_board_product="S25 ultra",
    )
    assert format_windows_os_version(registry) == "Windows 11 Pro 25H2"
    assert format_windows_os_build(registry) == "26200.9974"
    assert _windows_model_and_chip(registry) == ("YXK S25 ultra", "Intel(R) N150")

    win10 = WindowsSystemRegistry(
        product_name="Windows 10 Enterprise",
        display_version="22H2",
        current_build_number="19045",
    )
    assert format_windows_os_version(win10) == "Windows 10 Enterprise 22H2"
    assert format_windows_os_build(win10) == "19045"


def test_host_architecture_uses_interpreter_platform_on_windows() -> None:
    # Even when PROCESSOR_ARCHITECTURE is stripped (machine=""), Windows reads
    # the build target from sysconfig.get_platform().
    assert (
        host_architecture(
            current_platform="win32", built_platform="win-amd64", machine=""
        )
        == "x86_64"
    )
    assert (
        host_architecture(
            current_platform="win32", built_platform="win-arm64", machine=""
        )
        == "aarch64"
    )
    assert (
        host_architecture(
            current_platform="darwin", built_platform="macosx-15-arm64", machine="arm64"
        )
        == "arm64"
    )


def test_aggregate_pdh_gpu_engine_utilization_sums_pids_and_takes_busiest_engine() -> None:
    samples = [
        ("pid_100_luid_0x00000000_0x00009F65_phys_0_eng_0_engtype_3D", 62.5),
        ("pid_200_luid_0x00000000_0x00009F65_phys_0_eng_0_engtype_3D", 25.0),
        ("pid_100_luid_0x00000000_0x00009F65_phys_0_eng_2_engtype_Copy", 40.0),
        ("pid_300_luid_0x00000001_0x0000ABCD_phys_0_eng_1_engtype_Compute_0", 75.0),
        ("pid_400_luid_0x00000001_0x0000ABCD_phys_0_eng_1_engtype_Compute_0", 50.0),
        ("malformed_instance_name", 99.0),
        ("pid_500_luid_0x00000000_0x00009F65_phys_0_eng_0_engtype_3D", -5.0),
    ]
    by_luid = aggregate_pdh_gpu_engine_utilization(samples)
    assert by_luid[(0x0, 0x9F65)] == pytest.approx(87.5)
    assert by_luid[(0x1, 0xABCD)] == pytest.approx(100.0)


def test_aggregate_pdh_energy_meter_watts_avoids_rapl_subrail_double_count() -> None:
    # Real Alder Lake-N PDH sample: PKG encloses PP0/PP1 and _Total is 0.0.
    rapl_samples = [
        ("RAPL_Package0_DRAM", 450.0),
        ("RAPL_Package0_PKG", 3550.0),
        ("RAPL_Package0_PP0", 800.0),
        ("RAPL_Package0_PP1", 600.0),
        ("_Total", 0.0),
    ]
    sys_w, igpu_w = aggregate_pdh_energy_meter_watts(rapl_samples)
    assert sys_w == pytest.approx(4.0)
    assert igpu_w == pytest.approx(0.6)

    # Zero unprimed RAPL sample yields None rather than a bogus 0W reading.
    assert aggregate_pdh_energy_meter_watts(
        [("RAPL_Package0_PKG", 0.0), ("_Total", 0.0)]
    ) == (None, None)

    # Non-RAPL Windows EMI meters use positive _Total or sum custom rails.
    assert aggregate_pdh_energy_meter_watts(
        [("SoC_Rail", 5200.0), ("_Total", 6400.0)]
    ) == (pytest.approx(6.4), None)
    assert aggregate_pdh_energy_meter_watts(
        [("Rail_A", 2500.0), ("Rail_B", 1500.0), ("_Total", 0.0)]
    ) == (pytest.approx(4.0), None)


def test_read_dxgi_system_profile_maps_unified_vs_discrete_power_and_utilization() -> None:
    unified_intel = DxgiAdapterReading(
        description="Intel(R) Graphics",
        vendor_id=0x8086,
        device_id=0x46D4,
        flags=0,
        dedicated_video_memory_bytes=134_217_728,
        shared_system_memory_bytes=8_454_277_120,
        local_budget_bytes=7_763_127_808,
        local_usage_bytes=0,
        non_local_budget_bytes=0,
        utilization_percent=64.0,
        power_watts=None,
        temperature_celsius=None,
    )
    unified_profile = read_dxgi_system_profile(
        (unified_intel,), system_power_watts=8.5
    )
    assert unified_profile is not None
    assert unified_profile.gpu_usage == pytest.approx(64.0)
    assert unified_profile.sys_power == pytest.approx(8.5)
    assert unified_profile.temp == 0.0
    assert unified_profile.accelerator is not None
    assert unified_profile.accelerator.utilization_ratio == pytest.approx(0.64)
    assert unified_profile.accelerator.power_watts is None
    assert unified_profile.accelerator.temperature_celsius is None

    # Discrete PCIe GPUs must NOT inherit CPU-only RAPL package watts when card
    # board power is unmeasured, while keeping measured card temp/power when set.
    discrete_unmeasured_power = DxgiAdapterReading(
        description="AMD Radeon RX 7900 XTX",
        vendor_id=0x1002,
        device_id=0x744C,
        flags=0,
        dedicated_video_memory_bytes=24 * 1024**3,
        shared_system_memory_bytes=32 * 1024**3,
        local_budget_bytes=23 * 1024**3,
        local_usage_bytes=0,
        non_local_budget_bytes=31 * 1024**3,
        dedicated_usage_bytes=2 * 1024**3,
        utilization_percent=91.0,
    )
    discrete_profile = read_dxgi_system_profile(
        (discrete_unmeasured_power,), system_power_watts=35.0
    )
    assert discrete_profile is not None
    assert discrete_profile.gpu_usage == pytest.approx(91.0)
    assert discrete_profile.sys_power == 0.0

    discrete_arc = DxgiAdapterReading(
        description="Intel(R) Arc(TM) A770 Graphics",
        vendor_id=0x8086,
        device_id=0x56A0,
        flags=0,
        dedicated_video_memory_bytes=16 * 1024**3,
        shared_system_memory_bytes=16 * 1024**3,
        local_budget_bytes=15 * 1024**3,
        local_usage_bytes=0,
        non_local_budget_bytes=15 * 1024**3,
        dedicated_usage_bytes=4 * 1024**3,
        utilization_percent=80.0,
        power_watts=165.0,
        temperature_celsius=62.0,
    )
    arc_profile = read_dxgi_system_profile((discrete_arc,), system_power_watts=40.0)
    assert arc_profile is not None
    assert arc_profile.gpu_usage == pytest.approx(80.0)
    assert arc_profile.temp == pytest.approx(62.0)
    assert arc_profile.sys_power == pytest.approx(165.0)
    assert arc_profile.accelerator is not None
    assert arc_profile.accelerator.power_watts == pytest.approx(165.0)
    assert arc_profile.accelerator.temperature_celsius == pytest.approx(62.0)


def test_pdh_status_and_sysman_power_domain_selection() -> None:
    assert is_valid_pdh_counter_status(PDH_CSTATUS_VALID_DATA) is True
    assert is_valid_pdh_counter_status(PDH_CSTATUS_NEW_DATA) is True
    assert is_valid_pdh_counter_status(0x800007D6) is False
    assert is_valid_pdh_counter_status(-2147481642) is False

    # When Sysman enumerates PACKAGE before CARD, discrete cards still get CARD
    # rather than under-reporting package power as whole-card board power.
    assert select_sysman_power_domain_handles(
        explicit_card_handle=None,
        domain_entries=[
            (101, False, ZES_POWER_DOMAIN_PACKAGE),
            (202, True, ZES_POWER_DOMAIN_CARD),  # subdevice ignored
            (303, False, ZES_POWER_DOMAIN_CARD),
        ],
    ) == (303, 101)

    # Explicit zesDeviceGetCardPowerDomain wins for card handle, and a device
    # exposing only PACKAGE leaves card_handle as None (unmeasured on discrete).
    assert select_sysman_power_domain_handles(
        explicit_card_handle=404,
        domain_entries=[(101, False, ZES_POWER_DOMAIN_PACKAGE)],
    ) == (404, 101)
    assert select_sysman_power_domain_handles(
        explicit_card_handle=None,
        domain_entries=[(101, False, ZES_POWER_DOMAIN_PACKAGE)],
    ) == (None, 101)

    # Sysman temperature selection retains only ZES_TEMP_SENSORS_GPU (1),
    # rejecting memory (2), board (6), VRM (8), and global/composite sensors.
    assert select_sysman_gpu_temp_sensor_handles(
        [
            (10, 0),  # ZES_TEMP_SENSORS_GLOBAL
            (20, ZES_TEMP_SENSORS_GPU),
            (30, 2),  # ZES_TEMP_SENSORS_MEMORY
            (40, 8),  # ZES_TEMP_SENSORS_VOLTAGE_REGULATOR
            (50, ZES_TEMP_SENSORS_GPU),
            (0, ZES_TEMP_SENSORS_GPU),  # null handle ignored
        ]
    ) == (20, 50)
    assert select_sysman_gpu_temp_sensor_handles([(30, 2), (40, 8)]) == ()


def test_amd_adl_adapter_deduplication_and_dxgi_device_matching() -> None:
    assert (
        parse_amd_adl_pci_device_id(
            r"PCI\VEN_1002&DEV_744C&SUBSYS_0E3A1002&REV_C8\6&1A2B3C4D&0&00000008"
        )
        == 0x744C
    )
    assert (
        parse_amd_adl_pci_device_id(
            "", "PCI_VEN_1002&DEV_15bf&SUBSYS_01231002&REV_C1_4&1111"
        )
        == 0x15BF
    )
    assert parse_amd_adl_pci_device_id(r"PCI\VEN_8086&DEV_46D4") is None

    # Multi-head dGPU on bus 3 (inactive head 0 + active head 1), headless
    # compute dGPU on bus 9, Ryzen APU on bus 101, and a ghost non-existent entry.
    deduped = deduplicate_amd_adl_adapters(
        [
            (0, 3, 0, 0, True, False, 0x744C),
            (1, 3, 0, 0, True, True, 0x744C),
            (2, 9, 0, 0, True, False, 0x744C),
            (3, 101, 0, 0, True, True, 0x15BF),
            (4, 12, 0, 0, False, False, 0x73BF),
        ]
    )
    assert deduped == (
        (1, (3, 0, 0), 0x744C),
        (2, (9, 0, 0), 0x744C),
        (3, (101, 0, 0), 0x15BF),
    )

    # Even when DXGI lists bus 9 (desktop-primary) before bus 3 on dual identical
    # RX 7900 XTX cards, physical PCI BDF routes each card to its exact ADL index.
    assert match_amd_adl_adapter_indices(
        [
            (0x15BF, (101, 0, 0)),
            (0x744C, (9, 0, 0)),
            (0x744C, (3, 0, 0)),
            (0x744C, (42, 0, 0)),
        ],
        deduped,
    ) == (3, 2, 1, None)

    # Without PCI BDF, unique device IDs still match, whereas ambiguous duplicate
    # identical cards stay None rather than cross-wiring two cards' metrics.
    assert match_amd_adl_adapter_indices(
        [(0x15BF, None), (0x744C, None), (0x744C, None)],
        deduped,
    ) == (3, None, None)
    assert match_amd_adl_adapter_indices(
        [(0x15BF, None), (0x744C, None)],
        ((1, (3, 0, 0), 0x744C), (3, (101, 0, 0), 0x15BF)),
    ) == (3, 1)


def test_amd_pmlog_and_overdrive_sensor_normalization() -> None:
    # Discrete Radeon prefers BOARD_POWER (73) over ASIC_POWER (23), and EDGE (8)
    # over GFX (28), ignoring non-die sensors such as VRM/Hotspot.
    discrete_sensors = {
        ADL_PMLOG_TEMPERATURE_EDGE: (True, 63),
        ADL_PMLOG_TEMPERATURE_GFX: (True, 65),
        27: (True, 88),  # HOTSPOT ignored
        ADL_PMLOG_ASIC_POWER: (True, 265),
        ADL_PMLOG_BOARD_POWER: (True, 312),
    }
    assert extract_amd_pmlog_metrics(discrete_sensors, is_unified=False) == (
        63.0,
        312.0,
    )

    # Discrete fallback when BOARD_POWER is unsupported uses ASIC_POWER.
    asic_only = {
        ADL_PMLOG_TEMPERATURE_EDGE: (False, 0),
        ADL_PMLOG_TEMPERATURE_GFX: (True, 58),
        ADL_PMLOG_ASIC_POWER: (True, 185),
        ADL_PMLOG_BOARD_POWER: (False, 0),
    }
    assert extract_amd_pmlog_metrics(asic_only, is_unified=False) == (58.0, 185.0)

    # Unified Ryzen APU reads GFX_POWER (30) and SOC temperature fallback (29),
    # never mistaking BOARD_POWER for iGPU draw.
    apu_sensors = {
        ADL_PMLOG_TEMPERATURE_SOC: (True, 49),
        ADL_PMLOG_GFX_POWER: (True, 14),
        ADL_PMLOG_BOARD_POWER: (True, 54),
    }
    assert extract_amd_pmlog_metrics(apu_sensors, is_unified=True) == (49.0, 14.0)

    # OverdriveN millidegrees and Overdrive6 8-fractional-bit Watts fallbacks.
    assert normalize_amd_overdrive_millidegrees(54_500) == pytest.approx(54.5)
    assert normalize_amd_overdrive_millidegrees(0) is None
    assert normalize_amd_overdrive_millidegrees(195_000) is None

    assert normalize_amd_overdrive6_q8_watts(140 * 256 + 128) == pytest.approx(140.5)
    assert normalize_amd_overdrive6_q8_watts(0) is None
    assert normalize_amd_overdrive6_q8_watts(3000 * 256) is None


@pytest.mark.skipif(sys.platform != "win32", reason="Win32 ctypes ADL structure check")
def test_windows_amd_adl_reader_graceful_fallback_and_mock_abi(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if sys.platform != "win32":
        return
    import ctypes

    from skulk.utils.info_gatherer import _dxgi_windows

    # 1. Force WinDLL to raise OSError so missing atiadlxx.dll is deterministic
    # even on a Windows machine with a real supported Radeon card installed.
    def _raise_missing_dll(_path: str) -> object:
        raise OSError("atiadlxx.dll unavailable")

    with monkeypatch.context() as missing_ctx:
        missing_ctx.setattr(ctypes, "WinDLL", _raise_missing_dll)
        missing_reader = _dxgi_windows._AmdAdlReader()
        assert missing_reader.read_for_dxgi_devices([(0x744C, (3, 0, 0), False)]) == (
            (None, None),
        )
        missing_reader.close()

    # 2. Exercise full 64-bit ctypes struct packing and callback ABI against a fake DLL.
    destroyed: list[int] = []

    class _FakeFn:
        def __init__(self, impl: object) -> None:
            self._impl = impl
            self.argtypes: object = None
            self.restype: object = None

        def __call__(self, *args: object) -> int:
            return self._impl(*args)  # type: ignore[operator]

    def _create_ctx(malloc_cb: object, enum_connected: int, ctx_ptr: object) -> int:
        assert enum_connected == 1
        # Verify the registered stdcall malloc callback allocates real CRT heap memory.
        allocated = malloc_cb(64)  # type: ignore[operator]
        assert isinstance(allocated, int) and allocated != 0
        ctypes.cdll.ucrtbase.free(ctypes.c_void_p(allocated))
        ctx_obj = ctypes.cast(ctx_ptr, ctypes.POINTER(ctypes.c_void_p))  # type: ignore[arg-type]
        ctx_obj[0] = 0xAD10_0001
        return 0

    def _destroy_ctx(ctx: ctypes.c_void_p) -> int:
        val = ctx.value if isinstance(ctx, ctypes.c_void_p) else int(ctx)  # type: ignore[arg-type]
        if val:
            destroyed.append(int(val))
        return 0

    def _num_adapters(_ctx: object, count_ptr: object) -> int:
        c_ptr = ctypes.cast(count_ptr, ctypes.POINTER(ctypes.c_int))  # type: ignore[arg-type]
        c_ptr[0] = 2
        return 0

    def _adapter_info(_ctx: object, info_ptr: object, byte_size: int) -> int:
        arr = ctypes.cast(info_ptr, ctypes.POINTER(_dxgi_windows._AdlAdapterInfo))  # type: ignore[arg-type]
        assert byte_size == 2 * ctypes.sizeof(_dxgi_windows._AdlAdapterInfo)
        arr[0].iAdapterIndex = 0
        arr[0].iBusNumber = 3
        arr[0].iDeviceNumber = 0
        arr[0].iFunctionNumber = 0
        arr[0].iVendorID = 0x1002
        arr[0].iExist = 1
        arr[0].iPresent = 1
        arr[0].strPNPString = br"PCI\VEN_1002&DEV_744C&SUBSYS_0E3A1002"

        arr[1].iAdapterIndex = 1
        arr[1].iBusNumber = 9
        arr[1].iDeviceNumber = 0
        arr[1].iFunctionNumber = 0
        arr[1].iVendorID = 1002  # legacy decimal vendor encoding
        arr[1].iExist = 1
        arr[1].iPresent = 0
        arr[1].strPNPString = br"PCI\VEN_1002&DEV_67DF&SUBSYS_0B361002"
        return 0

    def _query_pmlog(_ctx: object, adapter_index: int, out_ptr: object) -> int:
        if adapter_index != 0:
            return -1
        out = ctypes.cast(out_ptr, ctypes.POINTER(_dxgi_windows._AdlPmLogDataOutput))[0]  # type: ignore[arg-type]
        out.sensors[ADL_PMLOG_TEMPERATURE_EDGE].supported = 1
        out.sensors[ADL_PMLOG_TEMPERATURE_EDGE].value = 61
        out.sensors[ADL_PMLOG_BOARD_POWER].supported = 1
        out.sensors[ADL_PMLOG_BOARD_POWER].value = 295
        return 0

    def _odn_temp(
        _ctx: object, adapter_index: int, temp_type: int, temp_ptr: object
    ) -> int:
        assert temp_type == 1
        if adapter_index != 1:
            return -1
        t_ptr = ctypes.cast(temp_ptr, ctypes.POINTER(ctypes.c_int))  # type: ignore[arg-type]
        t_ptr[0] = 52_250
        return 0

    def _od6_power(
        _ctx: object, adapter_index: int, power_type: int, power_ptr: object
    ) -> int:
        assert power_type == 0
        if adapter_index != 1:
            return -1
        p_ptr = ctypes.cast(power_ptr, ctypes.POINTER(ctypes.c_int))  # type: ignore[arg-type]
        p_ptr[0] = 135 * 256 + 64
        return 0

    class _FakeAdlDll:
        ADL2_Main_Control_Create = _FakeFn(_create_ctx)
        ADL2_Main_Control_Destroy = _FakeFn(_destroy_ctx)
        ADL2_Adapter_NumberOfAdapters_Get = _FakeFn(_num_adapters)
        ADL2_Adapter_AdapterInfo_Get = _FakeFn(_adapter_info)
        ADL2_New_QueryPMLogData_Get = _FakeFn(_query_pmlog)
        ADL2_OverdriveN_Temperature_Get = _FakeFn(_odn_temp)
        ADL2_Overdrive6_CurrentPower_Get = _FakeFn(_od6_power)

    monkeypatch.setattr(ctypes, "WinDLL", lambda _path: _FakeAdlDll())
    reader = _dxgi_windows._AmdAdlReader()
    readings = reader.read_for_dxgi_devices(
        [(0x67DF, (9, 0, 0), False), (0x744C, (3, 0, 0), False)]
    )
    assert readings[0][0] == pytest.approx(52.25)
    assert readings[0][1] == pytest.approx(135.25)
    assert readings[1] == (61.0, 295.0)
    reader.close()
    assert destroyed == [0xAD10_0001]


@pytest.mark.skipif(sys.platform != "win32", reason="live Win32 COM/Job check")
def test_live_windows_registry_dxgi_and_kill_on_close_job() -> None:
    from skulk.worker.runner.server_job import bind_server_to_runner_lifetime

    registry = read_windows_system_registry()
    assert registry.current_build_number != ""
    assert format_windows_os_version(registry).startswith("Windows")
    _ = read_dxgi_adapters()

    sampler = WindowsGpuTelemetrySampler()
    try:
        primed = sampler.prime()
        time.sleep(0.2)
        snap = sampler.sample()
        assert len(snap.adapters) == len(primed)
    finally:
        sampler.close()

    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        guard = bind_server_to_runner_lifetime(child)
        assert guard is not None
        assert child.poll() is None
        guard.close()
        deadline = time.monotonic() + 5.0
        while child.poll() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        assert child.poll() is not None
        assert not psutil.pid_exists(child.pid)
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=5)
