# pyright: reportPrivateUsage=false, reportAny=false, reportUnknownMemberType=false
# pyright: reportAttributeAccessIssue=false, reportUnknownLambdaType=false
"""A llama-server reply reports how many of its tokens were thinking.

llama-server's usage holds one completion count and no thinking count, so the
runner counts the thinking text with the server's own tokenizer when the reply
ends. These tests drive both request paths against a stand-in server whose
``/tokenize`` counts words.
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
from skulk.worker.runner.llama_server.channel_text_parser import (
    GemmaChannelTextParser,
)
from skulk.worker.runner.llama_server.runner import Runner


class _Reply:
    def __init__(self, payload: dict[str, Any], lines: list[str] | None = None) -> None:
        self._payload = payload
        self._lines = lines or []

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
    """Stand-in llama-server: a chat reply, and a tokenizer that counts words."""

    def __init__(
        self,
        payload: dict[str, Any] | None = None,
        lines: list[str] | None = None,
        tokenizer_works: bool = True,
    ) -> None:
        self.payload = payload or {}
        self.lines = lines or []
        self.tokenizer_works = tokenizer_works
        self.tokenized: list[str] = []

    def __enter__(self) -> _Server:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def post(self, url: str, **kwargs: Any) -> _Reply:
        if url.endswith("/tokenize"):
            if not self.tokenizer_works:
                raise httpx.ConnectError("server gone")
            text = kwargs["json"]["content"]
            assert kwargs["json"]["add_special"] is False
            self.tokenized.append(text)
            return _Reply({"tokens": list(range(len(text.split())))})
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
    runner._max_concurrency = 1
    runner.bound_instance = SimpleNamespace(bound_node_id=NodeId("node-1"))
    runner.shard_metadata = SimpleNamespace(resolved_backend="llama_server-vulkan")
    runner._admission_inflight = {task.task_id: 1}
    runner._admission_lock = threading.Lock()
    runner._status_lock = threading.Lock()
    runner._inflight = 0
    runner._uses_channel_parser = False
    runner.event_sender = SimpleNamespace(send=events.append)
    monkeypatch.setattr(runner, "_is_cancelled", lambda _tid: False)
    monkeypatch.setattr(runner, "_server_peak_memory", lambda: Memory(in_bytes=0))
    monkeypatch.setattr(httpx, "Client", lambda **_kw: server)
    return runner


def _line(delta: dict[str, Any], finish: str | None = None, **extra: Any) -> str:
    chunk = {"choices": [{"delta": delta, "finish_reason": finish}], **extra}
    return f"data: {json.dumps(chunk)}"


def _timings(prompt: int, predicted: int) -> dict[str, Any]:
    return {
        "prompt_n": prompt,
        "prompt_ms": 10.0,
        "predicted_n": predicted,
        "predicted_ms": 100.0,
    }


def _terminal(events: list[object]) -> TokenChunk:
    chunks = [
        e.chunk
        for e in events
        if isinstance(e, ChunkGenerated) and isinstance(e.chunk, TokenChunk)
    ]
    assert chunks[-1].finish_reason is not None
    return chunks[-1]


def test_streamed_reply_reports_its_thinking_tokens(monkeypatch: Any) -> None:
    task = _task(tools=False)
    events: list[object] = []
    server = _Server(
        lines=[
            _line({"reasoning_content": "seventeen times"}),
            _line({"reasoning_content": " twenty is three forty"}),
            _line({"content": "391"}),
            _line({}, finish="stop", timings=_timings(25, 9)),
            "data: [DONE]",
        ]
    )
    runner = _runner(events, monkeypatch, task, server)

    runner._generate_streaming(task, {}, ModelId("m"), task.command_id)

    usage = _terminal(events).usage
    assert usage is not None
    assert usage.prompt_tokens == 25
    assert usage.completion_tokens == 9
    # Six words of thinking, counted once from the joined text.
    assert usage.completion_tokens_details.reasoning_tokens == 6
    assert server.tokenized == ["seventeen times twenty is three forty"]


def test_streamed_reply_without_thinking_reports_zero_and_asks_nothing(
    monkeypatch: Any,
) -> None:
    task = _task(tools=False)
    events: list[object] = []
    server = _Server(
        lines=[
            _line({"content": "391"}),
            _line({}, finish="stop", timings=_timings(25, 2)),
            "data: [DONE]",
        ]
    )
    runner = _runner(events, monkeypatch, task, server)

    runner._generate_streaming(task, {}, ModelId("m"), task.command_id)

    usage = _terminal(events).usage
    assert usage is not None
    assert usage.completion_tokens_details.reasoning_tokens == 0
    assert server.tokenized == []


def test_channel_marked_thinking_is_counted(monkeypatch: Any) -> None:
    # Gemma 4 writes its thinking inside content; the runner splits it out,
    # and that split text is what gets counted.
    task = _task(tools=False)
    events: list[object] = []
    server = _Server(
        lines=[
            _line({"content": "<|channel>thought\nlet me work it out<channel|>391"}),
            _line({}, finish="stop", timings=_timings(25, 12)),
            "data: [DONE]",
        ]
    )
    runner = _runner(events, monkeypatch, task, server)
    runner._uses_channel_parser = True

    runner._generate_streaming(task, {}, ModelId("m"), task.command_id)

    thinking_sent = "".join(
        e.chunk.text
        for e in events
        if isinstance(e, ChunkGenerated)
        and isinstance(e.chunk, TokenChunk)
        and e.chunk.is_thinking
    )
    assert thinking_sent.strip() != ""
    usage = _terminal(events).usage
    assert usage is not None
    assert usage.completion_tokens_details.reasoning_tokens == len(
        thinking_sent.split()
    )
    assert server.tokenized == [thinking_sent]


def test_a_reply_still_ends_when_the_tokenizer_cannot_be_asked(
    monkeypatch: Any,
) -> None:
    task = _task(tools=False)
    events: list[object] = []
    server = _Server(
        lines=[
            _line({"reasoning_content": "some thinking"}),
            _line({"content": "391"}),
            _line({}, finish="stop", timings=_timings(25, 4)),
            "data: [DONE]",
        ],
        tokenizer_works=False,
    )
    runner = _runner(events, monkeypatch, task, server)

    runner._generate_streaming(task, {}, ModelId("m"), task.command_id)

    terminal = _terminal(events)
    assert terminal.finish_reason == "stop"
    assert terminal.usage is not None
    assert terminal.usage.completion_tokens == 4
    assert terminal.usage.completion_tokens_details.reasoning_tokens == 0


def test_prose_answer_to_a_tools_request_reports_its_thinking(
    monkeypatch: Any,
) -> None:
    task = _task(tools=True)
    events: list[object] = []
    server = _Server(
        payload={
            "choices": [
                {
                    "message": {
                        "reasoning_content": "no tool is needed here",
                        "content": "It is sunny.",
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 40, "completion_tokens": 11},
        }
    )
    runner = _runner(events, monkeypatch, task, server)

    runner._generate_with_tools(task, {}, ModelId("m"), task.command_id)

    usage = _terminal(events).usage
    assert usage is not None
    assert usage.prompt_tokens == 40
    assert usage.completion_tokens == 11
    assert usage.completion_tokens_details.reasoning_tokens == 5


def test_tool_call_reports_the_thinking_that_led_to_it(monkeypatch: Any) -> None:
    task = _task(tools=True)
    events: list[object] = []
    server = _Server(
        payload={
            "choices": [
                {
                    "message": {
                        "reasoning_content": "the user wants the weather",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "get_weather", "arguments": "{}"},
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 40, "completion_tokens": 20},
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
    usage = calls[0].usage
    assert usage is not None
    assert usage.completion_tokens == 20
    assert usage.completion_tokens_details.reasoning_tokens == 5


CHANNEL_CONTENT = (
    "<|channel>thought\nThe user wants the weather in Paris, so I call the "
    "tool.<channel|>"
)


def _channel_thinking(content: str) -> str:
    parser = GemmaChannelTextParser()
    pieces = parser.feed(content) + parser.flush()
    return "".join(text for text, is_thinking in pieces if is_thinking)


def test_tool_call_counts_thinking_kept_inside_content(monkeypatch: Any) -> None:
    # What a running Gemma 4 server returns for a tool call with thinking on:
    # no reasoning_content, and the thinking channel inside content.
    task = _task(tools=True)
    events: list[object] = []
    server = _Server(
        payload={
            "choices": [
                {
                    "message": {
                        "content": CHANNEL_CONTENT,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": '{"city":"Paris"}',
                                },
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 71, "completion_tokens": 74},
        }
    )
    runner = _runner(events, monkeypatch, task, server)
    runner._uses_channel_parser = True

    runner._generate_with_tools(task, {}, ModelId("m"), task.command_id)

    calls = [
        e.chunk
        for e in events
        if isinstance(e, ChunkGenerated) and isinstance(e.chunk, ToolCallChunk)
    ]
    assert len(calls) == 1
    expected = _channel_thinking(CHANNEL_CONTENT)
    assert expected.strip() != ""
    usage = calls[0].usage
    assert usage is not None
    assert usage.completion_tokens == 74
    assert usage.completion_tokens_details.reasoning_tokens == len(expected.split())
    assert server.tokenized == [expected]


def test_tool_call_with_an_empty_thinking_channel_counts_nothing(
    monkeypatch: Any,
) -> None:
    # Thinking off: the server still returns an empty channel in content.
    task = _task(tools=True)
    events: list[object] = []
    server = _Server(
        payload={
            "choices": [
                {
                    "message": {
                        "content": "<|channel>thought\n<channel|>",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "get_weather", "arguments": "{}"},
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 73, "completion_tokens": 15},
        }
    )
    runner = _runner(events, monkeypatch, task, server)
    runner._uses_channel_parser = True

    runner._generate_with_tools(task, {}, ModelId("m"), task.command_id)

    calls = [
        e.chunk
        for e in events
        if isinstance(e, ChunkGenerated) and isinstance(e.chunk, ToolCallChunk)
    ]
    assert len(calls) == 1
    assert calls[0].usage is not None
    assert calls[0].usage.completion_tokens_details.reasoning_tokens == 0


def test_channel_marked_prose_answer_to_a_tools_request(monkeypatch: Any) -> None:
    task = _task(tools=True)
    events: list[object] = []
    content = "<|channel>thought\nno tool is needed here<channel|>It is sunny."
    server = _Server(
        payload={
            "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 40, "completion_tokens": 20},
        }
    )
    runner = _runner(events, monkeypatch, task, server)
    runner._uses_channel_parser = True

    runner._generate_with_tools(task, {}, ModelId("m"), task.command_id)

    chunks = [
        e.chunk
        for e in events
        if isinstance(e, ChunkGenerated) and isinstance(e.chunk, TokenChunk)
    ]
    thinking_sent = "".join(c.text for c in chunks if c.is_thinking)
    visible_sent = "".join(c.text for c in chunks if not c.is_thinking)
    assert thinking_sent == _channel_thinking(content)
    assert visible_sent == "It is sunny."
    usage = _terminal(events).usage
    assert usage is not None
    assert usage.completion_tokens_details.reasoning_tokens == len(
        thinking_sent.split()
    )


def test_streamed_truncated_tool_call_preserves_length_finish(
    monkeypatch: Any,
) -> None:
    """A streamed tool call truncated by max_tokens must preserve finish_reason=length."""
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
            _line({}, finish="length", timings=_timings(25, 9)),
            "data: [DONE]",
        ]
    )
    runner = _runner(events, monkeypatch, task, server)

    runner._generate_streaming(task, {}, ModelId("m"), task.command_id)

    tool_chunks = [
        e.chunk
        for e in events
        if isinstance(e, ChunkGenerated) and isinstance(e.chunk, ToolCallChunk)
    ]
    assert tool_chunks == []
    assert _terminal(events).finish_reason == "length"


def test_streamed_tool_call_without_terminal_finish_raises(monkeypatch: Any) -> None:
    """An interrupted tool-call stream with no finish_reason must not emit partial calls."""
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
