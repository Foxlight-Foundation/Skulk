"""Unit tests for MpReceiver async batching, FIFO EOF preservation, and pickling."""

from __future__ import annotations

import multiprocessing as mp

import anyio
import pytest

from skulk.utils.channels import EndOfStream, MpSender, mp_channel


def _send_burst_and_close(sender: MpSender[int], count: int) -> None:
    """Child-process helper sending ``count`` integers and closing cleanly."""
    for i in range(count):
        sender.send(i)
    sender.close()
    sender.join()


@pytest.mark.asyncio
async def test_mp_receiver_async_delivers_cross_process_burst_before_eof() -> None:
    """Async receive drains queued bursts cleanly and preserves EndOfStream order."""
    sender, receiver = mp_channel[int]()
    ctx = mp.get_context("spawn")
    proc = ctx.Process(target=_send_burst_and_close, args=(sender, 40))
    proc.start()
    try:
        received: list[int] = []
        async for item in receiver:
            received.append(item)
        assert received == list(range(40))
    finally:
        proc.join(timeout=10)
        if proc.is_alive():
            proc.kill()
            proc.join()


@pytest.mark.asyncio
async def test_mp_receiver_async_wakes_and_excludes_local_state_from_pickle() -> None:
    """Blocking receive_async wakes cleanly and omits local cache from __getstate__."""
    sender, receiver = mp_channel[str]()

    async def produce() -> None:
        await anyio.sleep(0.02)
        for i in range(5):
            sender.send(f"tok-{i}")

    received: list[str] = []
    async with anyio.create_task_group() as tg:
        tg.start_soon(produce)
        for _ in range(5):
            received.append(await receiver.receive_async())

    assert received == [f"tok-{i}" for i in range(5)]
    state = receiver.__getstate__()
    assert "_receive_limiter" not in state
    assert "_pending" not in state
    receiver.close()
    sender.close()
    sender.join()


@pytest.mark.asyncio
async def test_mp_receiver_delivers_pending_before_end_of_stream() -> None:
    """When a burst ends with EndOfStream, every item precedes EndOfStream."""
    sender, receiver = mp_channel[int]()
    ctx = mp.get_context("spawn")
    proc = ctx.Process(target=_send_burst_and_close, args=(sender, 10))
    proc.start()
    try:
        out: list[int] = []
        while True:
            try:
                out.append(await receiver.receive_async())
            except EndOfStream:
                break
        assert out == list(range(10))
    finally:
        proc.join(timeout=10)
        if proc.is_alive():
            proc.kill()
            proc.join()
