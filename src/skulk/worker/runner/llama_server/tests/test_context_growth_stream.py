# pyright: reportPrivateUsage=false, reportAny=false, reportUnknownMemberType=false
# pyright: reportAttributeAccessIssue=false, reportUnknownLambdaType=false
"""A streamed reply that cannot grow its KV reservation ends as a length stop.

llama-server fails every in-flight request when its shared KV pool runs out, so
the runner ends the one reply that has no room left, with
``finish_reason="length"``, before that can happen. These tests drive the real
streaming path against a stand-in server.
"""

from __future__ import annotations

from typing import Any

from skulk.shared.types.chunks import TokenChunk
from skulk.shared.types.common import ModelId
from skulk.shared.types.events import ChunkGenerated
from skulk.worker.runner.llama_server.runner import _ContextLease
from skulk.worker.runner.llama_server.tests.test_reasoning_token_count import (
    _line,
    _runner,
    _Server,
    _task,
    _timings,
)


def _token_chunks(events: list[object]) -> list[TokenChunk]:
    return [
        e.chunk
        for e in events
        if isinstance(e, ChunkGenerated) and isinstance(e.chunk, TokenChunk)
    ]


def test_reply_without_room_ends_with_a_length_stop(monkeypatch: Any) -> None:
    task = _task(tools=False)
    events: list[object] = []
    server = _Server(
        lines=[
            _line({"content": "one"}, timings=_timings(1000, 100)),
            _line({"content": " two"}, timings=_timings(1000, 3900)),
            _line({"content": " never sent"}, timings=_timings(1000, 3901)),
            _line({}, finish="stop", timings=_timings(1000, 3902)),
            "data: [DONE]",
        ]
    )
    runner = _runner(events, monkeypatch, task, server)
    runner._serving_context_tokens = 16384
    lease = _ContextLease(1000, 5096, 16384)
    seen: list[int] = []

    def headroom(_lease: _ContextLease, generated: int) -> bool:
        seen.append(generated)
        # The pool is full: past the stop margin the reply must end.
        return generated < 3900

    monkeypatch.setattr(runner, "_ensure_context_headroom", headroom)

    runner._generate_streaming(task, {}, ModelId("m"), task.command_id, lease=lease)

    chunks = _token_chunks(events)
    text = "".join(chunk.text for chunk in chunks)
    assert text == "one two"
    assert chunks[-1].finish_reason == "length"
    assert sum(1 for chunk in chunks if chunk.finish_reason is not None) == 1
    # The engine's own generated count drives the check, not the piece count.
    assert seen == [100, 3900]


def test_reply_with_room_streams_to_its_natural_end(monkeypatch: Any) -> None:
    task = _task(tools=False)
    events: list[object] = []
    server = _Server(
        lines=[
            _line({"content": "a"}),
            _line({"content": "b"}),
            _line({}, finish="stop", timings=_timings(10, 2)),
            "data: [DONE]",
        ]
    )
    runner = _runner(events, monkeypatch, task, server)
    lease = _ContextLease(10, 4106, 16384)
    monkeypatch.setattr(runner, "_ensure_context_headroom", lambda _l, _g: True)

    runner._generate_streaming(task, {}, ModelId("m"), task.command_id, lease=lease)

    chunks = _token_chunks(events)
    assert "".join(chunk.text for chunk in chunks) == "ab"
    assert chunks[-1].finish_reason == "stop"
