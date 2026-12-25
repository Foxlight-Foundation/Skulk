# pyright: reportPrivateUsage=false
"""Long prompts must not trip the Windows graphics timeout on Intel graphics."""

import pytest

from skulk.utils.info_gatherer.windows_gpu import DxgiAdapterReading
from skulk.worker.runner.llama_server import runner

_INTEL = 0x8086
_NVIDIA = 0x10DE
_AMD = 0x1002


def _adapter(vendor: int, dedicated: int = 0) -> DxgiAdapterReading:
    return DxgiAdapterReading(
        description="GPU",
        vendor_id=vendor,
        device_id=1,
        flags=0,
        dedicated_video_memory_bytes=dedicated,
        shared_system_memory_bytes=8 << 30,
        non_local_budget_bytes=(8 << 30) if dedicated else 0,
    )


@pytest.mark.parametrize(
    ("adapters", "small_steps"),
    [
        ((_adapter(_INTEL),), True),
        # A dedicated card does the work, so the built-in graphics do not matter.
        ((_adapter(_INTEL), _adapter(_NVIDIA, 8 << 30)), False),
        ((_adapter(_INTEL, 12 << 30),), False),
        # llama.cpp already sizes jobs for slow AMD graphics.
        ((_adapter(_AMD),), False),
        ((), False),
    ],
)
def test_only_built_in_intel_graphics_get_small_prompt_steps(
    monkeypatch: pytest.MonkeyPatch,
    adapters: tuple[DxgiAdapterReading, ...],
    small_steps: bool,
) -> None:
    monkeypatch.setattr(runner, "read_dxgi_adapters", lambda: adapters)
    expected = ["--ubatch-size", "128"] if small_steps else []
    assert runner._prompt_batch_server_args("llama_server-vulkan") == expected


@pytest.mark.parametrize("backend", [None, "llama_server-cpu", "llama_server-cuda"])
def test_other_backends_never_look_at_the_graphics(
    monkeypatch: pytest.MonkeyPatch, backend: str | None
) -> None:
    def unexpected() -> tuple[DxgiAdapterReading, ...]:
        raise AssertionError("read the graphics adapters")

    monkeypatch.setattr(runner, "read_dxgi_adapters", unexpected)
    assert runner._prompt_batch_server_args(backend) == []
