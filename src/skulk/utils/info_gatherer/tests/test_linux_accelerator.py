"""A Linux node with two GPUs reports the one it can serve models from."""

from pathlib import Path

import pytest

from skulk.shared.types.memory import Memory
from skulk.shared.types.profiling import AcceleratorMetrics
from skulk.utils.info_gatherer import linux_accelerator, linux_gpu, nvidia_gpu
from skulk.utils.info_gatherer.linux_accelerator import (
    choose_reported_vendor,
    reported_amd_gpu_device,
)

_DEVICE = Path("/fake/card1/device")


def _amd(vram_gb: float, unified: bool | None) -> AcceleratorMetrics:
    return AcceleratorMetrics(
        vendor="amd",
        name="AMD GPU",
        vram_total_bytes=Memory.from_gb(vram_gb).in_bytes,
        gtt_total_bytes=Memory.from_gb(64).in_bytes,
        unified_memory=unified,
    )


def _nvidia(vram_gb: float | None) -> AcceleratorMetrics:
    return AcceleratorMetrics(
        vendor="nvidia",
        name="NVIDIA GeForce RTX 4090",
        vram_total_bytes=None if vram_gb is None else Memory.from_gb(vram_gb).in_bytes,
    )


@pytest.mark.parametrize(
    ("amd", "nvidia", "pinned", "expected"),
    [
        # One vendor: that vendor, whatever is pinned.
        (_amd(0.5, True), None, None, "amd"),
        (_amd(0.5, True), None, "nvidia", "amd"),
        (None, _nvidia(24), None, "nvidia"),
        (None, _nvidia(24), "amd", "nvidia"),
        (None, None, None, None),
        # The ordinary PC: AMD integrated graphics beside an NVIDIA card. The
        # kernel may or may not say the AMD device shares host memory.
        (_amd(0.5, True), _nvidia(24), None, "nvidia"),
        (_amd(0.5, None), _nvidia(24), None, "nvidia"),
        # An integrated GPU with a large memory carve still shares host
        # memory, so its size does not outrank the card.
        (_amd(64, True), _nvidia(24), None, "nvidia"),
        # Two discrete cards: the one with more dedicated memory.
        (_amd(24, False), _nvidia(12), None, "amd"),
        (_amd(16, False), _nvidia(24), None, "nvidia"),
        (_amd(24, None), _nvidia(12), None, "amd"),
        # An NVIDIA device that reports no memory loses only to a discrete card.
        (_amd(24, False), _nvidia(None), None, "amd"),
        (_amd(0.5, True), _nvidia(None), None, "nvidia"),
        # An operator's pin wins when both exist.
        (_amd(0.5, True), _nvidia(24), "amd", "amd"),
        (_amd(24, False), _nvidia(12), "nvidia", "nvidia"),
        (_amd(24, False), _nvidia(12), " NVIDIA ", "nvidia"),
    ],
)
def test_reported_vendor(
    amd: AcceleratorMetrics | None,
    nvidia: AcceleratorMetrics | None,
    pinned: str | None,
    expected: str | None,
) -> None:
    assert choose_reported_vendor(amd, nvidia, pinned) == expected


def _host(
    monkeypatch: pytest.MonkeyPatch,
    *,
    amd: AcceleratorMetrics | None,
    nvidia: AcceleratorMetrics | None,
    pinned: str | None = None,
    nvidia_read_fails: bool = False,
) -> None:
    """Describe one machine's GPUs to the chooser."""
    monkeypatch.setattr(linux_accelerator, "_logged_choice", None)
    if pinned is None:
        monkeypatch.delenv(nvidia_gpu.GPU_TELEMETRY_VENDOR_ENV, raising=False)
    else:
        monkeypatch.setenv(nvidia_gpu.GPU_TELEMETRY_VENDOR_ENV, pinned)

    def find_device() -> Path | None:
        return _DEVICE if amd is not None else None

    def read_amd(_device: Path) -> AcceleratorMetrics:
        assert amd is not None
        return amd

    def load_nvml() -> object | None:
        return object() if nvidia is not None else None

    def has_nvidia_gpu(_nvml: object) -> bool:
        return True

    def read_nvidia(_nvml: object) -> AcceleratorMetrics:
        if nvidia_read_fails:
            raise RuntimeError("driver mismatch")
        assert nvidia is not None
        return nvidia

    monkeypatch.setattr(linux_gpu, "find_amd_gpu_device", find_device)
    monkeypatch.setattr(linux_gpu, "read_accelerator_metrics", read_amd)
    monkeypatch.setattr(nvidia_gpu, "load_nvml", load_nvml)
    monkeypatch.setattr(nvidia_gpu, "has_nvidia_gpu", has_nvidia_gpu)
    monkeypatch.setattr(nvidia_gpu, "read_accelerator_metrics", read_nvidia)


def test_amd_only_and_nvidia_only_nodes_report_what_they_always_did(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _host(monkeypatch, amd=_amd(0.5, True), nvidia=None)
    assert reported_amd_gpu_device() == _DEVICE

    _host(monkeypatch, amd=None, nvidia=_nvidia(24))
    assert reported_amd_gpu_device() is None


def test_integrated_amd_beside_an_nvidia_card_reports_the_card_without_any_setting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _host(monkeypatch, amd=_amd(0.5, None), nvidia=_nvidia(24))

    assert reported_amd_gpu_device() is None


def test_pin_is_honored_in_both_directions(monkeypatch: pytest.MonkeyPatch) -> None:
    _host(monkeypatch, amd=_amd(0.5, True), nvidia=_nvidia(24), pinned="amd")
    assert reported_amd_gpu_device() == _DEVICE

    _host(monkeypatch, amd=_amd(24, False), nvidia=_nvidia(12), pinned="nvidia")
    assert reported_amd_gpu_device() is None


def test_unreadable_nvidia_card_does_not_take_the_amd_gpu_away(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _host(
        monkeypatch,
        amd=_amd(0.5, True),
        nvidia=_nvidia(24),
        nvidia_read_fails=True,
    )

    assert reported_amd_gpu_device() == _DEVICE
