# pyright: reportPrivateUsage=false, reportAny=false, reportUnknownMemberType=false
# pyright: reportAttributeAccessIssue=false, reportUnknownLambdaType=false
"""vLLM tool calling: launch flags, parser resolution, and the round trip.

Mirrors the llama_server tool-call test harness: the runner is driven with a
canned server response, so these tests cover the proxy conversion without a
GPU or a live server.
"""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from skulk.shared.models.model_cards import (
    ModelCard,
    ModelTask,
    RuntimeCapabilityCardConfig,
    ToolingCardConfig,
)
from skulk.shared.types.chunks import ErrorChunk, TokenChunk, ToolCallChunk
from skulk.shared.types.common import CommandId, ModelId, NodeId
from skulk.shared.types.events import ChunkGenerated
from skulk.shared.types.memory import Memory
from skulk.shared.types.tasks import TextGeneration
from skulk.shared.types.text_generation import TextGenerationTaskParams
from skulk.shared.types.worker.instances import InstanceId
from skulk.worker.runner.vllm.plain_chat import PLAIN_CHAT_STOP
from skulk.worker.runner.vllm.runner import (
    Runner,
    build_vllm_serve_args,
    resolve_vllm_tool_call_parser,
)


def _serve_args(**overrides: object) -> list[str]:
    kwargs: dict[str, object] = dict(
        binary="/opt/vllm/bin/vllm",
        model_dir=Path("/models/org--repo"),
        served_model_name="org/repo",
        host="127.0.0.1",
        port=51234,
        max_model_len=8192,
        gpu_memory_utilization=0.9,
        trust_remote_code=False,
        max_num_seqs=32,
    )
    kwargs.update(overrides)
    return build_vllm_serve_args(**kwargs)  # type: ignore[arg-type]


def _card(
    family: str = "qwen",
    tooling: ToolingCardConfig | None = None,
    runtime: RuntimeCapabilityCardConfig | None = None,
) -> ModelCard:
    return ModelCard(
        model_id=ModelId("org/repo"),
        storage_size=Memory.from_mb(100),
        n_layers=2,
        hidden_size=64,
        supports_tensor=False,
        tasks=[ModelTask.TextGeneration],
        family=family,
        capabilities=["text"],
        tooling=tooling,
        runtime=runtime,
    )


def test_serve_args_pair_tool_parser_flags() -> None:
    args = _serve_args(tool_call_parser="hermes")
    # vLLM refuses --tool-call-parser without --enable-auto-tool-choice.
    assert "--enable-auto-tool-choice" in args
    assert args[args.index("--tool-call-parser") + 1] == "hermes"


def test_serve_args_omit_tool_flags_without_parser() -> None:
    args = _serve_args()
    assert "--enable-auto-tool-choice" not in args
    assert "--tool-call-parser" not in args


def test_parser_resolution_explicit_runtime_wins() -> None:
    card = _card(
        family="somefamily",
        runtime=RuntimeCapabilityCardConfig(vllm_tool_call_parser="mistral"),
    )
    assert resolve_vllm_tool_call_parser(card) == "mistral"


def test_parser_resolution_is_explicit_only() -> None:
    """No family fallback: one family string spans tool-call generations
    with different wire formats (Qwen2.5 Hermes JSON vs Qwen3.6 XML), so
    only the explicit runtime pin resolves a parser."""
    declared_without_pin = _card(
        tooling=ToolingCardConfig(supports_tool_calling=True)
    )
    assert resolve_vllm_tool_call_parser(declared_without_pin) is None
    assert resolve_vllm_tool_call_parser(_card()) is None


class _FakeResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, Any]:
        return self._payload


class _FakeClient:
    def __init__(self, payload: dict[str, Any], seen: dict[str, Any]) -> None:
        self._payload = payload
        self._seen = seen

    def __enter__(self) -> "_FakeClient":
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def post(self, _url: str, **kwargs: Any) -> _FakeResponse:
        self._seen.update(kwargs.get("json") or {})
        return _FakeResponse(self._payload)


def _tool_task() -> TextGeneration:
    return TextGeneration(
        command_id=CommandId(),
        task_params=TextGenerationTaskParams(
            model=ModelId("m"),
            input=[],
            tools=[{"type": "function", "function": {"name": "get_weather"}}],
            tool_choice="auto",
        ),
        instance_id=InstanceId("i"),
    )


def _runner(events: list[object], monkeypatch: Any, task: TextGeneration) -> Any:
    runner: Any = object.__new__(Runner)
    runner.base_url = "http://127.0.0.1:0"
    runner.bound_instance = SimpleNamespace(bound_node_id=NodeId("node-7"))
    runner.shard_metadata = SimpleNamespace(resolved_backend="vllm-cuda")
    runner._admission_inflight = {task.task_id: 2}
    runner._admission_lock = threading.Lock()
    runner._status_lock = threading.Lock()
    runner._inflight = 0
    runner._max_concurrency = 4
    runner._tool_call_parser = "hermes"
    runner._plain_chat = False
    runner.event_sender = SimpleNamespace(send=events.append)
    monkeypatch.setattr(runner, "_is_cancelled", lambda _tid: False)
    monkeypatch.setattr(runner, "_server_peak_memory", lambda: Memory(in_bytes=0))
    return runner


def test_tool_round_trip_emits_stamped_tool_call_chunk(monkeypatch: Any) -> None:
    task = _tool_task()
    events: list[object] = []
    runner = _runner(events, monkeypatch, task)
    seen: dict[str, Any] = {}
    payload = {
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
        "usage": {"prompt_tokens": 5, "completion_tokens": 7},
    }
    monkeypatch.setattr(httpx, "Client", lambda **_kw: _FakeClient(payload, seen))

    runner._generate_with_tools(task, {}, ModelId("m"), task.command_id)

    # The request carried tools, tool_choice, and forced non-streaming.
    assert seen["tools"] == task.task_params.tools
    assert seen["tool_choice"] == "auto"
    assert seen["stream"] is False

    tool_chunks = [
        e.chunk
        for e in events
        if isinstance(e, ChunkGenerated) and isinstance(e.chunk, ToolCallChunk)
    ]
    assert len(tool_chunks) == 1
    assert tool_chunks[0].tool_calls[0].name == "get_weather"
    stats = tool_chunks[0].stats
    assert stats is not None
    # Runner attribution (#596), exactly like the streaming path.
    assert stats.serving_node == "node-7"
    assert stats.serving_backend == "vllm-cuda"
    assert stats.in_flight_at_admission == 2


@pytest.mark.parametrize(
    "reasoning_key",
    [
        # vLLM's non-streamed ChatMessage carries reasoning only as `reasoning`
        # (vllm/entrypoints/openai/chat_completion/protocol.py at 0.28 and 0.31).
        "reasoning",
        # DeepSeek-style servers name it `reasoning_content`; still accepted.
        "reasoning_content",
    ],
)
def test_prose_answer_falls_back_to_tokens(monkeypatch: Any, reasoning_key: str) -> None:
    task = _tool_task()
    events: list[object] = []
    runner = _runner(events, monkeypatch, task)
    payload = {
        "choices": [
            {
                "message": {"content": "no tool needed", reasoning_key: "hmm"},
                "finish_reason": "length",
            }
        ],
        "usage": {"prompt_tokens": 3, "completion_tokens": 4},
    }
    monkeypatch.setattr(httpx, "Client", lambda **_kw: _FakeClient(payload, {}))

    runner._generate_with_tools(task, {}, ModelId("m"), task.command_id)

    tokens = [
        e.chunk
        for e in events
        if isinstance(e, ChunkGenerated) and isinstance(e.chunk, TokenChunk)
    ]
    assert [t.text for t in tokens if t.is_thinking] == ["hmm"]
    assert [t.text for t in tokens if not t.is_thinking and t.text] == [
        "no tool needed"
    ]
    # Truncation is preserved, not collapsed to "stop".
    assert tokens[-1].finish_reason == "length"


def test_mid_flight_cancel_emits_nothing(monkeypatch: Any) -> None:
    task = _tool_task()
    events: list[object] = []
    runner = _runner(events, monkeypatch, task)
    payload: dict[str, Any] = {"choices": [{"message": {"content": "x"}}], "usage": {}}
    monkeypatch.setattr(httpx, "Client", lambda **_kw: _FakeClient(payload, {}))
    # Not cancelled at entry, cancelled after the POST returns.
    calls = iter([False, True])
    monkeypatch.setattr(runner, "_is_cancelled", lambda _tid: next(calls))

    runner._generate_with_tools(task, {}, ModelId("m"), task.command_id)

    assert events == []


def test_tools_without_parser_surface_error_chunk(monkeypatch: Any) -> None:
    """A tool request against a server launched without the parser pair must
    fail loudly (#385 no-silent-empty), not silently drop the tools."""
    task = _tool_task()
    events: list[object] = []
    runner = _runner(events, monkeypatch, task)
    runner._tool_call_parser = None
    runner.shard_metadata = SimpleNamespace(
        resolved_backend="vllm-cuda",
        model_card=SimpleNamespace(model_id=ModelId("m"), runtime=None),
    )
    monkeypatch.setattr(runner, "_was_cancelled", lambda _tid: False)

    runner._generate(task)

    errors = [
        e.chunk
        for e in events
        if isinstance(e, ChunkGenerated) and isinstance(e.chunk, ErrorChunk)
    ]
    assert len(errors) == 1
    message = errors[0].error_message
    assert "tool" in message.lower()
    # The pin is the only way to get a parser: there is no family fallback,
    # so the message must not send an operator looking for one.
    assert "runtime.vllm_tool_call_parser" in message
    assert "family default" not in message


@pytest.mark.parametrize("plain", [True, False])
def test_only_a_plain_chat_request_carries_the_end_marker(
    monkeypatch: Any, plain: bool
) -> None:
    """Without the marker a base model writes the user's next turn itself."""
    task = TextGeneration(
        command_id=CommandId(),
        task_params=TextGenerationTaskParams(model=ModelId("m"), input=[]),
        instance_id=InstanceId("i"),
    )
    runner = _runner([], monkeypatch, task)
    runner._plain_chat = plain
    runner.shard_metadata = SimpleNamespace(
        resolved_backend="vllm-cuda", model_card=_card()
    )
    monkeypatch.setattr(runner, "_was_cancelled", lambda _tid: False)
    sent: list[dict[str, Any]] = []

    def capture(_task: object, body: dict[str, Any], *_rest: object) -> None:
        sent.append(body)

    monkeypatch.setattr(runner, "_generate_streaming", capture)

    runner._generate(task)

    assert sent[0].get("stop") == ([PLAIN_CHAT_STOP] if plain else None)


def test_truncated_tool_call_surfaces_length_not_a_call(monkeypatch: Any) -> None:
    """finish_reason length with parsed tool_calls means the arguments were
    cut mid-generation; surfacing them as an executable call would hand the
    caller incomplete JSON as a success."""
    task = _tool_task()
    events: list[object] = []
    runner = _runner(events, monkeypatch, task)
    payload: dict[str, Any] = {
        "choices": [
            {
                "message": {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": '{"ci'},
                        }
                    ],
                },
                "finish_reason": "length",
            }
        ],
        "usage": {"prompt_tokens": 5, "completion_tokens": 7},
    }
    monkeypatch.setattr(httpx, "Client", lambda **_kw: _FakeClient(payload, {}))

    runner._generate_with_tools(task, {}, ModelId("m"), task.command_id)

    kinds = [type(e.chunk).__name__ for e in events if isinstance(e, ChunkGenerated)]
    assert "ToolCallChunk" not in kinds
    terminal = [
        e.chunk
        for e in events
        if isinstance(e, ChunkGenerated) and isinstance(e.chunk, TokenChunk)
    ][-1]
    assert terminal.finish_reason == "length"


def test_content_filter_finish_is_preserved_in_fallback(monkeypatch: Any) -> None:
    task = _tool_task()
    events: list[object] = []
    runner = _runner(events, monkeypatch, task)
    payload: dict[str, Any] = {
        "choices": [
            {
                "message": {"content": "I cannot help with that."},
                "finish_reason": "content_filter",
            }
        ],
        "usage": {"prompt_tokens": 3, "completion_tokens": 4},
    }
    monkeypatch.setattr(httpx, "Client", lambda **_kw: _FakeClient(payload, {}))

    runner._generate_with_tools(task, {}, ModelId("m"), task.command_id)

    terminal = [
        e.chunk
        for e in events
        if isinstance(e, ChunkGenerated) and isinstance(e.chunk, TokenChunk)
    ][-1]
    assert terminal.finish_reason == "content_filter"
