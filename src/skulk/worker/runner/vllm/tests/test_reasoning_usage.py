# pyright: reportPrivateUsage=false, reportAny=false, reportUnknownMemberType=false
# pyright: reportAttributeAccessIssue=false, reportUnknownLambdaType=false
"""A vLLM reply passes on the thinking-token count vLLM reports.

vLLM counts a reply's thinking tokens itself when the model runs with a
reasoning parser, and reports them in its usage. The runner used to rebuild
usage from its own stats and lost that count.
"""

from __future__ import annotations

import json
import threading
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from skulk.shared.types.chunks import TokenChunk, ToolCallChunk
from skulk.shared.types.common import CommandId, ModelId, NodeId
from skulk.shared.types.events import ChunkGenerated
from skulk.shared.types.memory import Memory
from skulk.shared.types.tasks import TextGeneration
from skulk.shared.types.text_generation import TextGenerationTaskParams
from skulk.shared.types.worker.instances import InstanceId
from skulk.worker.runner.vllm.runner import Runner

USAGE: dict[str, Any] = {
    "prompt_tokens": 30,
    "completion_tokens": 200,
    "total_tokens": 230,
    "prompt_tokens_details": {"cached_tokens": 12},
    "completion_tokens_details": {"reasoning_tokens": 150},
}


class _Reply:
    def __init__(self, payload: dict[str, Any], lines: list[str] | None = None) -> None:
        self._payload = payload
        self._lines = lines or []
        self.status_code = 200

    def __enter__(self) -> _Reply:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, Any]:
        return self._payload

    def iter_lines(self) -> list[str]:
        return self._lines


class _Server:
    def __init__(
        self, payload: dict[str, Any] | None = None, lines: list[str] | None = None
    ) -> None:
        self.payload = payload or {}
        self.lines = lines or []

    def __enter__(self) -> _Server:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def post(self, _url: str, **_kwargs: Any) -> _Reply:
        return _Reply(self.payload)

    def stream(self, _method: str, _url: str, **_kwargs: Any) -> _Reply:
        return _Reply({}, self.lines)


def _task(tools: bool) -> TextGeneration:
    return TextGeneration(
        command_id=CommandId(),
        task_params=TextGenerationTaskParams(
            model=ModelId("m"),
            input=[],
            tools=[{"type": "function", "function": {"name": "get_weather"}}]
            if tools
            else None,
        ),
        instance_id=InstanceId("i"),
    )


def _runner(
    events: list[object], monkeypatch: Any, task: TextGeneration, server: _Server
) -> Any:
    runner: Any = object.__new__(Runner)
    runner.base_url = "http://127.0.0.1:0"
    runner.bound_instance = SimpleNamespace(bound_node_id=NodeId("node-7"))
    runner.shard_metadata = SimpleNamespace(resolved_backend="vllm-cuda")
    runner._admission_inflight = {task.task_id: 1}
    runner._admission_lock = threading.Lock()
    runner._status_lock = threading.Lock()
    runner._inflight = 0
    runner._max_concurrency = 4
    runner._tool_call_parser = "hermes"
    runner.event_sender = SimpleNamespace(send=events.append)
    monkeypatch.setattr(runner, "_is_cancelled", lambda _tid: False)
    monkeypatch.setattr(runner, "_server_peak_memory", lambda: Memory(in_bytes=0))
    monkeypatch.setattr(httpx, "Client", lambda **_kw: server)
    return runner


def _line(delta: dict[str, Any], finish: str | None = None) -> str:
    chunk = {"choices": [{"delta": delta, "finish_reason": finish}]}
    return f"data: {json.dumps(chunk)}"


def _terminal(events: list[object]) -> TokenChunk:
    chunks = [
        e.chunk
        for e in events
        if isinstance(e, ChunkGenerated) and isinstance(e.chunk, TokenChunk)
    ]
    assert chunks[-1].finish_reason is not None
    return chunks[-1]


def test_streamed_reply_passes_on_the_engines_thinking_count(
    monkeypatch: Any,
) -> None:
    task = _task(tools=False)
    events: list[object] = []
    server = _Server(
        lines=[
            _line({"reasoning": "working it out"}),
            _line({"content": "391"}),
            _line({}, finish="stop"),
            # The include_usage chunk: no choices, the engine's counts.
            f"data: {json.dumps({'choices': [], 'usage': USAGE})}",
            "data: [DONE]",
        ]
    )
    runner = _runner(events, monkeypatch, task, server)

    runner._generate_streaming(task, {}, ModelId("m"), task.command_id)

    usage = _terminal(events).usage
    assert usage is not None
    assert usage.prompt_tokens == 30
    assert usage.completion_tokens == 200
    assert usage.completion_tokens_details.reasoning_tokens == 150
    assert usage.prompt_tokens_details.cached_tokens == 12


def test_streamed_reply_without_a_usage_chunk_leaves_usage_to_the_stats(
    monkeypatch: Any,
) -> None:
    # No engine report: nothing is invented, and the chat adapter falls back
    # to the generation's stats as it did before.
    task = _task(tools=False)
    events: list[object] = []
    server = _Server(
        lines=[_line({"content": "391"}), _line({}, finish="stop"), "data: [DONE]"]
    )
    runner = _runner(events, monkeypatch, task, server)

    runner._generate_streaming(task, {}, ModelId("m"), task.command_id)

    assert _terminal(events).usage is None


def test_prose_answer_to_a_tools_request_passes_on_the_count(
    monkeypatch: Any,
) -> None:
    task = _task(tools=True)
    events: list[object] = []
    server = _Server(
        payload={
            "choices": [
                {
                    "message": {"content": "It is sunny.", "reasoning": "no tool"},
                    "finish_reason": "stop",
                }
            ],
            "usage": USAGE,
        }
    )
    runner = _runner(events, monkeypatch, task, server)

    runner._generate_with_tools(task, {}, ModelId("m"), task.command_id)

    usage = _terminal(events).usage
    assert usage is not None
    assert usage.completion_tokens_details.reasoning_tokens == 150


def test_tool_call_passes_on_the_count(monkeypatch: Any) -> None:
    task = _task(tools=True)
    events: list[object] = []
    server = _Server(
        payload={
            "choices": [
                {
                    "message": {
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "get_weather", "arguments": "{}"},
                            }
                        ]
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": USAGE,
        }
    )
    runner = _runner(events, monkeypatch, task, server)

    runner._generate_with_tools(task, {}, ModelId("m"), task.command_id)

    calls = [
        e.chunk
        for e in events
        if isinstance(e, ChunkGenerated) and isinstance(e.chunk, ToolCallChunk)
    ]
    assert len(calls) == 1
    assert calls[0].usage is not None
    assert calls[0].usage.completion_tokens_details.reasoning_tokens == 150


def test_streamed_tool_call_without_terminal_finish_raises(monkeypatch: Any) -> None:
    """An interrupted streamed tool call with no finish_reason must raise, not publish."""
    task = _task(tools=True)
    events: list[object] = []
    server = _Server(
        lines=[
            _line(
                {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": '{"ci'},
                        }
                    ]
                }
            ),
        ]
    )
    runner = _runner(events, monkeypatch, task, server)

    with pytest.raises(RuntimeError, match="ended before tool call finished"):
        runner._generate_streaming(task, {}, ModelId("m"), task.command_id)

    tool_chunks = [
        e.chunk
        for e in events
        if isinstance(e, ChunkGenerated) and isinstance(e.chunk, ToolCallChunk)
    ]
    assert tool_chunks == []
