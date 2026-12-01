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
    DxgiAdapterReading,
    WindowsSystemRegistry,
    dxgi_accelerator_metrics,
    dxgi_gpu_facts,
    format_windows_os_build,
    format_windows_os_version,
    is_software_dxgi_adapter,
    is_unified_dxgi_adapter,
    read_dxgi_adapters,
    read_windows_system_registry,
    select_primary_dxgi_adapter,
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


@pytest.mark.skipif(sys.platform != "win32", reason="live Win32 COM/Job check")
def test_live_windows_registry_dxgi_and_kill_on_close_job() -> None:
    from skulk.worker.runner.server_job import bind_server_to_runner_lifetime

    registry = read_windows_system_registry()
    assert registry.current_build_number != ""
    assert format_windows_os_version(registry).startswith("Windows")
    _ = read_dxgi_adapters()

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
