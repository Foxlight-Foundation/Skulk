# pyright: reportPrivateUsage=false
"""Gathering-side tests: env classification, device-list parsing, injection."""

import sys
from collections.abc import Sequence
from pathlib import Path
from typing import cast
from unittest.mock import Mock

import pytest

from skulk.facts import probe
from skulk.facts.inventory import hardware_class_inventory
from skulk.facts.probe import gather_node_facts, parse_list_devices_output
from skulk.shared.types.node_facts import LlamaServerDeviceProbe
from skulk.utils.info_gatherer.nvidia_gpu import NvmlLike


def _write_stub_script(
    path: Path,
    *,
    stdout_lines: Sequence[str] = (),
    stderr_lines: Sequence[str] = (),
    exit_code: int = 0,
) -> Path:
    """Write a tiny cross-platform executable stub script (``.cmd`` on Windows)."""
    if sys.platform == "win32":
        target = path.with_suffix(".cmd")
        lines = ["@echo off"]
        lines.extend(f"echo {line}" for line in stdout_lines)
        lines.extend(f"echo {line} 1>&2" for line in stderr_lines)
        lines.append(f"exit /b {exit_code}")
        target.write_text("\r\n".join(lines) + "\r\n", encoding="utf-8")
        return target
    lines = ["#!/bin/sh"]
    lines.extend(f'echo "{line}"' for line in stdout_lines)
    lines.extend(f'echo "{line}" >&2' for line in stderr_lines)
    if exit_code != 0:
        lines.append(f"exit {exit_code}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def _make_executable(path: Path) -> Path:
    return _write_stub_script(path)


# --- --list-devices parsing ----------------------------------------------


def test_parse_cuda_device_list() -> None:
    output = "Available devices:\n  CUDA0: NVIDIA A40 (46068 MiB, 45403 MiB free)\n"
    assert parse_list_devices_output(output) == ("cuda",)


def test_parse_vulkan_device_list() -> None:
    output = (
        "Available devices:\n"
        "  Vulkan0: AMD Radeon Graphics (RADV GFX1151) (65536 MiB, 64000 MiB free)\n"
    )
    assert parse_list_devices_output(output) == ("vulkan",)


def test_parse_dedupes_and_preserves_order() -> None:
    output = (
        "Available devices:\n"
        "  ROCm0: AMD Instinct MI300X (196608 MiB, 190000 MiB free)\n"
        "  ROCm1: AMD Instinct MI300X (196608 MiB, 190000 MiB free)\n"
        "  Vulkan0: AMD Radeon Graphics (8192 MiB, 8000 MiB free)\n"
    )
    assert parse_list_devices_output(output) == ("rocm", "vulkan")


def test_parse_cpu_only_build_reports_nothing() -> None:
    assert parse_list_devices_output("Available devices:\n") == ()


def test_parse_maps_metal_and_ignores_unknown_prefixes() -> None:
    # The macOS build names Metal devices "MTL0"; an unrecognized prefix
    # (including a hypothetical "Metal0") is still ignored.
    output = "  MTL0: Apple M4 (18186 MiB, 18185 MiB free)\n  BLAS: Accelerate\n  Widget0: nonsense\n  Metal0: x\n"
    assert parse_list_devices_output(output) == ("metal",)


def test_binary_fact_states(tmp_path: Path) -> None:
    binary = _make_executable(tmp_path / "llama-server")
    non_exec = tmp_path / "flat-file"
    non_exec.write_text("data")

    facts = gather_node_facts(
        env={"SKULK_LLAMA_SERVER_BIN": str(binary), "SKULK_VLLM_BIN": str(non_exec)},
        platform="linux",
        nvidia_presence=False,
        drm_root=tmp_path / "no-drm",
        # A synthetic device probe is irrelevant here; the real probe would
        # run the tmp shell script, so keep the declaration chain empty and
        # accept whatever it reports -- assertions below only cover states.
    )
    assert facts.llama_server_binary.state == "ok"
    assert facts.vllm_binary.state == "not_executable"
    assert facts.rpc_server_binary.state == "not_configured"


def test_binary_fact_missing_path(tmp_path: Path) -> None:
    facts = gather_node_facts(
        env={"SKULK_LLAMA_SERVER_BIN": str(tmp_path / "nope")},
        platform="linux",
        nvidia_presence=False,
        drm_root=tmp_path / "no-drm",
    )
    assert facts.llama_server_binary.state == "missing"
    # No usable binary => the device probe never ran.
    assert facts.llama_server_device_probe.outcome == "not_run"


# --- gathering ------------------------------------------------------------


def test_darwin_gathers_apple_gpu(tmp_path: Path) -> None:
    facts = gather_node_facts(env={}, platform="darwin", drm_root=tmp_path / "no-drm")
    assert [gpu.vendor for gpu in facts.gpus] == ["apple"]
    assert facts.gpus[0].detection_source == "apple_platform"


def test_nvidia_presence_only_yields_device_node_fact(tmp_path: Path) -> None:
    # NVML unavailable but the device is visibly present: the #612 shape.
    facts = gather_node_facts(
        env={},
        platform="linux",
        nvidia_presence=True,
        drm_root=tmp_path / "no-drm",
    )
    nvidia = facts.gpus_of("nvidia")
    assert len(nvidia) == 1
    assert nvidia[0].detection_source == "nvidia_device_node"
    assert nvidia[0].vram_total_bytes is None


def test_unavailable_nvidia_device_handle_remains_in_inventory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An inaccessible enumerated GPU must not disappear behind a qualified one."""
    nvml = Mock(spec=NvmlLike)
    monkeypatch.setattr(nvml, "nvmlDeviceGetCount", Mock(return_value=2))
    monkeypatch.setattr(
        nvml,
        "nvmlDeviceGetHandleByIndex",
        Mock(side_effect=[object(), RuntimeError("unavailable")]),
    )
    monkeypatch.setattr(nvml, "nvmlDeviceGetName", Mock(return_value="NVIDIA L40S"))
    monkeypatch.setattr(
        nvml, "nvmlDeviceGetCudaComputeCapability", Mock(return_value=(8, 9))
    )
    facts = gather_node_facts(
        env={},
        platform="linux",
        nvml=cast(NvmlLike, nvml),
        nvidia_presence=True,
        drm_root=tmp_path / "no-drm",
    )
    assert len(facts.gpus_of("nvidia")) == 2
    assert facts.gpus_of("nvidia")[1].index == 1
    assert facts.gpus_of("nvidia")[1].compute_capability is None
    assert {"nvidia:sm-8.9", "nvidia:sm-unknown", "nvidia:multiple-devices"}.issubset(
        hardware_class_inventory(facts)
    )


def test_amd_sysfs_devices_gathered(tmp_path: Path) -> None:
    device = tmp_path / "card0" / "device"
    device.mkdir(parents=True)
    (device / "gpu_busy_percent").write_text("3\n")
    (device / "mem_info_vram_total").write_text(str(8 * 2**30))
    (device / "mem_info_gtt_total").write_text(str(120 * 2**30))
    (device / "vendor").write_text("0x1002\n")
    (device / "device").write_text("0x1586\n")
    facts = gather_node_facts(
        env={}, platform="linux", nvidia_presence=False, drm_root=tmp_path
    )
    amd = facts.gpus_of("amd")
    assert len(amd) == 1
    assert amd[0].vram_total_bytes == 8 * 2**30
    assert amd[0].gtt_total_bytes == 120 * 2**30
    assert amd[0].pci_device_id == "1002:1586"


def test_windows_dxgi_gathers_igpu_and_filters_software_adapter() -> None:
    from skulk.utils.info_gatherer.windows_gpu import (
        DXGI_ADAPTER_FLAG_SOFTWARE,
        MICROSOFT_PCI_VENDOR_ID,
        DxgiAdapterReading,
    )

    igpu = DxgiAdapterReading(
        description="Intel(R) Graphics",
        vendor_id=0x8086,
        device_id=0x46D4,
        flags=0,
        dedicated_video_memory_bytes=128 * 1024**2,
        shared_system_memory_bytes=8 * 1024**3,
        local_budget_bytes=7 * 1024**3,
        local_usage_bytes=0,
        non_local_budget_bytes=0,
    )
    warp = DxgiAdapterReading(
        description="Microsoft Basic Render Driver",
        vendor_id=MICROSOFT_PCI_VENDOR_ID,
        device_id=0x008C,
        flags=DXGI_ADAPTER_FLAG_SOFTWARE,
        dedicated_video_memory_bytes=0,
        shared_system_memory_bytes=8 * 1024**3,
    )
    facts = gather_node_facts(
        env={},
        platform="win32",
        nvml=None,
        dxgi_adapters=(igpu, warp),
        nvidia_presence=False,
    )
    assert [gpu.vendor for gpu in facts.gpus] == ["intel"]
    assert facts.gpus[0].detection_source == "dxgi"
    assert facts.gpus[0].pci_device_id == "8086:46d4"
    assert facts.gpus[0].vram_total_bytes is None
    assert facts.gpus[0].gtt_total_bytes == 8 * 1024**3


def test_declarations_recorded_verbatim(tmp_path: Path) -> None:
    facts = gather_node_facts(
        env={
            "SKULK_LLAMA_CPP_BACKENDS": "vulkan, rocm",
            "SKULK_LLAMA_SERVER_BACKENDS": "cuda",
        },
        platform="linux",
        nvidia_presence=False,
        drm_root=tmp_path / "no-drm",
    )
    assert facts.declared_llama_cpp_backends == "vulkan, rocm"
    assert facts.declared_llama_server_backends == "cuda"
    assert facts.declared_vllm_backends is None


def test_device_probe_skipped_when_declaration_answers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A declaration overrides derivation, so the subprocess probe must not run.
    binary = _make_executable(tmp_path / "llama-server")

    def _must_not_run(path: str) -> LlamaServerDeviceProbe:
        raise AssertionError("device probe ran despite a declaration")

    monkeypatch.setattr(probe, "probe_llama_server_devices", _must_not_run)
    facts = gather_node_facts(
        env={
            "SKULK_LLAMA_SERVER_BIN": str(binary),
            "SKULK_LLAMA_SERVER_BACKENDS": "cuda",
        },
        platform="linux",
        nvidia_presence=False,
        drm_root=tmp_path / "no-drm",
    )
    assert facts.llama_server_device_probe.outcome == "not_run"


def test_device_probe_runs_real_binary(tmp_path: Path) -> None:
    # A stub llama-server that answers --list-devices like a CUDA build.
    binary = _write_stub_script(
        tmp_path / "llama-server",
        stdout_lines=(
            "Available devices:",
            "  CUDA0: NVIDIA A40 (46068 MiB, 45403 MiB free)",
        ),
    )
    facts = gather_node_facts(
        env={"SKULK_LLAMA_SERVER_BIN": str(binary)},
        platform="linux",
        nvidia_presence=False,
        drm_root=tmp_path / "no-drm",
    )
    assert facts.llama_server_device_probe.outcome == "devices"
    assert facts.llama_server_device_probe.computes == ("cuda",)


def test_device_probe_unsupported_flag(tmp_path: Path) -> None:
    binary = _write_stub_script(
        tmp_path / "llama-server",
        stderr_lines=("error: invalid argument: --list-devices",),
        exit_code=1,
    )
    facts = gather_node_facts(
        env={"SKULK_LLAMA_SERVER_BIN": str(binary)},
        platform="linux",
        nvidia_presence=False,
        drm_root=tmp_path / "no-drm",
    )
    assert facts.llama_server_device_probe.outcome == "unsupported"


def test_device_probe_crash_is_failed(tmp_path: Path) -> None:
    binary = _write_stub_script(
        tmp_path / "llama-server",
        stderr_lines=("boom",),
        exit_code=7,
    )
    facts = gather_node_facts(
        env={"SKULK_LLAMA_SERVER_BIN": str(binary)},
        platform="linux",
        nvidia_presence=False,
        drm_root=tmp_path / "no-drm",
    )
    assert facts.llama_server_device_probe.outcome == "failed"
    assert "boom" in facts.llama_server_device_probe.detail


def test_nvidia_smi_on_path_without_gpu_is_not_presence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # CUDA toolkit images run without a GPU: nvidia-smi exists but cannot
    # list a device, and must not fabricate a presence fact (PR #615 review).
    fake_smi = _write_stub_script(
        tmp_path / "nvidia-smi",
        stderr_lines=("Unable to determine the device handle",),
        exit_code=6,
    )

    def _fake_which(name: str) -> str:
        return str(fake_smi)

    monkeypatch.setattr(probe.shutil, "which", _fake_which)
    assert probe.nvidia_device_visibly_present() is False


def test_nvidia_smi_listing_a_device_is_presence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_smi = _write_stub_script(
        tmp_path / "nvidia-smi",
        stdout_lines=("GPU 0: NVIDIA A40 (UUID: GPU-abc)",),
    )

    def _fake_which(name: str) -> str:
        return str(fake_smi)

    monkeypatch.setattr(probe.shutil, "which", _fake_which)
    assert probe.nvidia_device_visibly_present() is True


def test_cpp_declaration_does_not_suppress_device_probe(tmp_path: Path) -> None:
    # Only the SERVER-specific declaration answers for the server binary; a
    # llama.cpp declaration must not skip the probe (PR #615 review).
    binary = _write_stub_script(
        tmp_path / "llama-server",
        stdout_lines=(
            "Available devices:",
            "  Vulkan0: AMD Radeon Graphics (8192 MiB, 8000 MiB free)",
        ),
    )
    facts = gather_node_facts(
        env={
            "SKULK_LLAMA_SERVER_BIN": str(binary),
            "SKULK_LLAMA_CPP_BACKENDS": "cuda",
        },
        platform="linux",
        nvidia_presence=False,
        drm_root=tmp_path / "no-drm",
    )
    assert facts.llama_server_device_probe.outcome == "devices"
    assert facts.llama_server_device_probe.computes == ("vulkan",)


def test_loader_error_echoing_flag_is_failed_not_unsupported(
    tmp_path: Path,
) -> None:
    # A crash whose output merely mentions the flag (usage text, echoed argv)
    # must classify as failed, not unsupported: unsupported falls back to
    # vendor inference, which would advertise GPU capability for a binary
    # that cannot run (PR #615 review).
    binary = _write_stub_script(
        tmp_path / "llama-server",
        stderr_lines=("error while loading shared libraries [argv: --list-devices]",),
        exit_code=127,
    )
    facts = gather_node_facts(
        env={"SKULK_LLAMA_SERVER_BIN": str(binary)},
        platform="linux",
        nvidia_presence=False,
        drm_root=tmp_path / "no-drm",
    )
    assert facts.llama_server_device_probe.outcome == "failed"


def test_apple_chip_class_is_observed_and_retains_legacy_matching(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Measured chip classes support exact wheels while generic claims keep matching."""
    monkeypatch.setattr(probe, "observe_apple_chip", lambda: "Apple M4")
    facts = gather_node_facts(env={}, platform="darwin", drm_root=tmp_path / "no-drm")
    assert facts.gpus[0].name == "Apple M4"
    assert {"apple", "apple:apple-gpu", "apple:apple-m4"} <= hardware_class_inventory(
        facts
    )
    monkeypatch.setattr(probe, "observe_apple_chip", lambda: None)
    missing = gather_node_facts(env={}, platform="darwin", drm_root=tmp_path / "no-drm")
    assert "apple:apple-m4" not in hardware_class_inventory(missing)


def test_amd_instruction_target_is_observed_independently_of_gpu_name(
    tmp_path: Path,
) -> None:
    """KFD ISA, rather than tested PCI names, selects compatible ROCm code objects."""
    from skulk.facts.probe import _amd_gpu_facts

    drm = tmp_path / "drm"
    device = drm / "card0" / "device"
    device.mkdir(parents=True)
    (device / "gpu_busy_percent").write_text("0")
    (device / "vendor").write_text("0x1002")
    (device / "device").write_text("0x74a1")
    kfd = tmp_path / "kfd"
    node = kfd / "0"
    node.mkdir(parents=True)
    (node / "properties").write_text(
        f"vendor_id 4098\ndevice_id {int('74a1', 16)}\ngfx_target_version 90402\n"
    )
    facts = _amd_gpu_facts(drm, kfd)
    assert len(facts) == 1
    assert facts[0].gpu_architecture == "gfx942"
    (node / "properties").write_text("broken")
    assert _amd_gpu_facts(drm, kfd)[0].gpu_architecture is None


def test_probe_llama_cpp_uses_subprocess_and_caches_without_importing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Probing llama_cpp must not load GPU driver libs into the main process."""
    import importlib.machinery
    import subprocess
    import sys

    monkeypatch.delitem(sys.modules, "llama_cpp", raising=False)
    probe._LLAMA_CPP_PROBE_CACHE.clear()

    # Fast-path when llama_cpp is absent: zero subprocesses spawned.
    spawn_calls: list[list[str]] = []

    def _no_spec(_name: str) -> None:
        return None

    def _fail_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        del args, kwargs
        raise AssertionError("subprocess must not run when llama_cpp is not installed")

    monkeypatch.setattr(probe.importlib.util, "find_spec", _no_spec)
    monkeypatch.setattr(probe.subprocess, "run", _fail_run)
    assert probe.probe_llama_cpp({}) == (False, None)

    # Installed llama_cpp: probe runs in subprocess, ignores noisy driver banners,
    # caches the result, and never adds llama_cpp to sys.modules.
    spec = importlib.machinery.ModuleSpec(
        "llama_cpp", None, origin="/fake/llama_cpp/__init__.py"
    )

    def _fake_spec(_name: str) -> importlib.machinery.ModuleSpec:
        return spec

    def _fake_run(
        cmd: list[str], **_kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        spawn_calls.append(cmd)
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout='ggml_vulkan: Found 1 Vulkan device\n{"importable": true, "gpu_offload": true}\n',
            stderr="",
        )

    monkeypatch.setattr(probe.importlib.util, "find_spec", _fake_spec)
    monkeypatch.setattr(probe.subprocess, "run", _fake_run)
    assert probe.probe_llama_cpp({"LD_LIBRARY_PATH": "/opt/gpu"}) == (True, True)
    assert probe.probe_llama_cpp({"LD_LIBRARY_PATH": "/opt/gpu"}) == (True, True)
    assert len(spawn_calls) == 1
    assert "-P" in spawn_calls[0]
    assert "llama_cpp" not in sys.modules

    # Subprocess failure degrades safely without raising.
    probe._LLAMA_CPP_PROBE_CACHE.clear()

    def _timeout_run(
        cmd: list[str], **_kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(cmd, 20.0)

    monkeypatch.setattr(probe.subprocess, "run", _timeout_run)
    assert probe.probe_llama_cpp({"LD_LIBRARY_PATH": "/opt/gpu"}) == (False, None)
