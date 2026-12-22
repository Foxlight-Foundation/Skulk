"""A mactop that cannot do its job must not leave a Mac without memory readings.

Placement ignores a node that reports no memory, so a broken monitoring tool
would otherwise take the whole machine out of use.
"""

from pathlib import Path

import anyio
import pytest

from skulk.shared.types.profiling import MemoryUsage
from skulk.utils.channels import channel
from skulk.utils.info_gatherer.info_gatherer import GatheredInfo, InfoGatherer


@pytest.mark.parametrize(
    "script",
    [
        pytest.param("#!/bin/sh\nexit 1\n", id="crashes"),
        pytest.param("#!/nonexistent/interpreter\n", id="cannot-start"),
        pytest.param("#!/bin/sh\necho not-json\nsleep 60\n", id="unreadable"),
        pytest.param("#!/bin/sh\nsleep 60\n", id="silent"),
    ],
)
async def test_memory_is_reported_when_mactop_fails(
    script: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every way mactop can fail still yields a usable memory reading."""
    monkeypatch.delenv("OVERRIDE_MEMORY_MB", raising=False)
    mactop = tmp_path / "mactop"
    mactop.write_text(script)
    mactop.chmod(0o755)
    info_send, info_recv = channel[GatheredInfo]()
    gatherer = InfoGatherer(info_sender=info_send, mactop_interval=0.01)
    with anyio.fail_after(20):
        async with anyio.create_task_group() as tg:
            tg.start_soon(gatherer._monitor_mactop, str(mactop))  # pyright: ignore[reportPrivateUsage]
            sample = await info_recv.receive()
            assert isinstance(sample, MemoryUsage)
            assert sample.ram_total.in_bytes > 0
            assert sample.ram_available.in_bytes > 0
            tg.cancel_scope.cancel()


async def test_a_mactop_that_keeps_failing_is_retried_less_often(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Restarts slow down to the cap, and each one still reports memory."""
    waits: list[float] = []

    class EnoughRestartsError(Exception):
        pass

    async def record(seconds: float) -> None:
        waits.append(seconds)
        if len(waits) == 7:
            raise EnoughRestartsError

    monkeypatch.setattr(anyio, "sleep", record)
    info_send, info_recv = channel[GatheredInfo]()
    gatherer = InfoGatherer(info_sender=info_send, mactop_interval=1)
    with pytest.raises(EnoughRestartsError):
        await gatherer._monitor_mactop(str(tmp_path / "missing"))  # pyright: ignore[reportPrivateUsage]
    assert waits == [1, 2, 4, 8, 10, 10, 10]
    samples = info_recv.collect()
    assert len(samples) == 7
    assert all(isinstance(sample, MemoryUsage) for sample in samples)
