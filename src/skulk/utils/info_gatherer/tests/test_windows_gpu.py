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
    dxgi_accelerator_metrics,
    dxgi_gpu_facts,
    format_windows_os_build,
    format_windows_os_version,
    is_software_dxgi_adapter,
    is_unified_dxgi_adapter,
    is_valid_pdh_counter_status,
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
