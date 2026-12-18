"""The psutil memory fallback gossips the figure the load guard checks.

On a Mac without mactop the gatherer falls back to psutil for memory
telemetry. It used to gossip psutil's ``available`` (free + inactive) while
the worker's pre-spawn guard checks the GPU-wireable figure, so the master
placed models single-node that the node itself then refused.
"""

from types import SimpleNamespace

import pytest

from skulk.shared.types.profiling import MachMemoryCategories
from skulk.utils.info_gatherer import info_gatherer

_GIB = 1024**3
_TOTAL = 24 * _GIB
_PSUTIL_AVAILABLE = 16 * _GIB
_CATEGORIES = MachMemoryCategories(
    wired_bytes=3 * _GIB,
    anonymous_bytes=6 * _GIB,
    compressor_bytes=1 * _GIB,
)
_WIREABLE = _TOTAL - 3 * _GIB - 6 * _GIB - 1 * _GIB


@pytest.fixture
def fake_psutil(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin psutil to a 24 GiB machine reporting 16 GiB available."""
    virtual = SimpleNamespace(total=_TOTAL, available=_PSUTIL_AVAILABLE)
    swap = SimpleNamespace(total=0, free=0)
    monkeypatch.setattr("psutil.virtual_memory", lambda: virtual)
    monkeypatch.setattr("psutil.swap_memory", lambda: swap)


def _set_vm_stat(
    monkeypatch: pytest.MonkeyPatch, categories: MachMemoryCategories | None
) -> None:
    async def read() -> MachMemoryCategories | None:
        return categories

    monkeypatch.setattr(info_gatherer, "_read_mach_memory_categories", read)


@pytest.mark.usefixtures("fake_psutil")
async def test_darwin_fallback_gossips_gpu_wireable_figure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(info_gatherer, "IS_DARWIN", True)
    _set_vm_stat(monkeypatch, _CATEGORIES)

    sample = await info_gatherer._psutil_memory_sample(override_memory=None)  # pyright: ignore[reportPrivateUsage]

    assert sample.ram_available.in_bytes == _WIREABLE
    assert sample.ram_total.in_bytes == _TOTAL


@pytest.mark.usefixtures("fake_psutil")
async def test_darwin_fallback_keeps_psutil_figure_when_vm_stat_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(info_gatherer, "IS_DARWIN", True)
    _set_vm_stat(monkeypatch, None)

    sample = await info_gatherer._psutil_memory_sample(override_memory=None)  # pyright: ignore[reportPrivateUsage]

    assert sample.ram_available.in_bytes == _PSUTIL_AVAILABLE


@pytest.mark.usefixtures("fake_psutil")
async def test_operator_override_wins_over_vm_stat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(info_gatherer, "IS_DARWIN", True)
    _set_vm_stat(monkeypatch, _CATEGORIES)

    sample = await info_gatherer._psutil_memory_sample(override_memory=5 * _GIB)  # pyright: ignore[reportPrivateUsage]

    assert sample.ram_available.in_bytes == 5 * _GIB


@pytest.mark.usefixtures("fake_psutil")
async def test_other_platforms_keep_psutil_figure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(info_gatherer, "IS_DARWIN", False)
    _set_vm_stat(monkeypatch, _CATEGORIES)

    sample = await info_gatherer._psutil_memory_sample(override_memory=None)  # pyright: ignore[reportPrivateUsage]

    assert sample.ram_available.in_bytes == _PSUTIL_AVAILABLE
