# pyright: reportPrivateUsage=false, reportMissingParameterType=false
"""llama.cpp runner cancellation safety (#123).

The tool-calling path runs one blocking, uninterruptible
``create_chat_completion``, so cancellation is honored at the boundaries around
it: an already-cancelled task skips the call, and a cancel that lands while the
call runs suppresses the result. In both cases no ``ChunkGenerated`` is emitted
and the task ends ``Cancelled`` rather than ``Complete``. A request that is not
cancelled still emits exactly one terminal chunk and completes.
"""

import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast

import pytest
from anyio import EndOfStream, WouldBlock

from skulk.api.types import Usage
from skulk.shared.models.model_cards import ModelCard, ModelTask
from skulk.shared.types.chunks import TokenChunk, ToolCallChunk
from skulk.shared.types.common import CommandId, ModelId, NodeId
from skulk.shared.types.events import ChunkGenerated, Event, TaskStatusUpdated
from skulk.shared.types.memory import Memory
from skulk.shared.types.tasks import LoadModel, TaskStatus, TextGeneration
from skulk.shared.types.text_generation import InputMessage, TextGenerationTaskParams
from skulk.shared.types.worker.instances import InstanceId
from skulk.shared.types.worker.runners import RunnerId, RunnerReady
from skulk.worker.runner.llama_cpp.runner import Runner
from skulk.worker.runner.llm_inference.think_text_parser import ThinkTextParser


class _CaptureSender:
    """Stand-in for the runner's MpSender that records every emitted event."""

    def __init__(self) -> None:
        self.events: list[Event] = []

    def send(self, item: Event) -> None:
        self.events.append(item)


class _OneShotReceiver:
    """Stand-in MpReceiver: serves a fixed task list, then ends the stream.

    The dispatch loop (ServedConcurrentDispatch) consumes via
    ``receive_timeout`` rather than iteration, and treats ``EndOfStream`` as
    the signal to drain and exit -- so an exhausted list ends ``main()``.
    """

    def __init__(self, items: list[object]) -> None:
        self._items = items

    def __enter__(self):
        return self

    def __exit__(self, *_: object) -> bool:
        return False

    def receive_timeout(self, _timeout: float) -> object:
        if self._items:
            return self._items.pop(0)
        raise EndOfStream


class _CancelReceiver:
    """MpReceiver stand-in: receive_nowait pops queued ids, else raises WouldBlock."""

    def __init__(self) -> None:
        self._queue: list[object] = []

    def push(self, task_id: object) -> None:
        self._queue.append(task_id)

    def receive_nowait(self) -> object:
        if self._queue:
            return self._queue.pop(0)
        raise WouldBlock


def _make_runner(cancel: _CancelReceiver) -> tuple[Runner, _CaptureSender]:
    sender = _CaptureSender()
    card = ModelCard(
        model_id=ModelId("some/gguf-model"),
        storage_size=Memory.from_bytes(1),
        n_layers=1,
        hidden_size=1,
        supports_tensor=False,
        tasks=[ModelTask.TextGeneration],
        gguf_file="model.gguf",
    )
    bound = SimpleNamespace(
        instance=SimpleNamespace(),
        bound_runner_id=RunnerId("r1"),
        bound_shard=SimpleNamespace(
            world_size=1,
            model_card=card,
            device_rank=0,
            resolved_backend="llama_cpp-vulkan",
        ),
        bound_node_id=NodeId("n1"),
    )
    runner = Runner(
        bound_instance=cast("object", bound),  # pyright: ignore[reportArgumentType]
        event_sender=cast("object", sender),  # pyright: ignore[reportArgumentType]
        task_receiver=cast("object", _OneShotReceiver([])),  # pyright: ignore[reportArgumentType]
        cancel_receiver=cast("object", cancel),  # pyright: ignore[reportArgumentType]
    )
    return runner, sender


def test_load_model_explicitly_disables_full_swa_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Dependency defaults must not expand SWA beyond admission's estimate."""
    from skulk.download import download_utils
    from skulk.shared.models.memory_estimate import LLAMA_CPP_FULL_SWA_CACHE

    captured: dict[str, object] = {}

    class _FakeLlama:
        def __init__(self, *, swa_full: bool, **kwargs: object) -> None:
            captured["swa_full"] = swa_full
            captured.update(kwargs)

    fake_module = ModuleType("llama_cpp")
    monkeypatch.setattr(fake_module, "Llama", _FakeLlama, raising=False)
    monkeypatch.setitem(sys.modules, "llama_cpp", fake_module)

    def _model_path(*_args: object) -> Path:
        return tmp_path

    monkeypatch.setattr(download_utils, "build_model_path", _model_path)
    (tmp_path / "model.gguf").touch()

    runner, _sender = _make_runner(_CancelReceiver())
    runner._load_model(LoadModel(instance_id=InstanceId("i1")))

    assert LLAMA_CPP_FULL_SWA_CACHE is False
    assert captured["swa_full"] is LLAMA_CPP_FULL_SWA_CACHE


def test_load_model_rejects_binding_that_silently_ignores_swa_full(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An older ``**kwargs``-only binding must fail before allocating memory."""

    class _LegacyLlama:
        def __init__(self, **_kwargs: object) -> None:
            pytest.fail("legacy binding must not be constructed")

    fake_module = ModuleType("llama_cpp")
    monkeypatch.setattr(fake_module, "Llama", _LegacyLlama, raising=False)
    monkeypatch.setitem(sys.modules, "llama_cpp", fake_module)

    runner, _sender = _make_runner(_CancelReceiver())
    with pytest.raises(RuntimeError, match="does not explicitly support swa_full"):
        runner._load_model(LoadModel(instance_id=InstanceId("i1")))


def _tool_task() -> TextGeneration:
    return TextGeneration(
        instance_id=InstanceId("i1"),
        command_id=CommandId("c1"),
        task_params=TextGenerationTaskParams.model_validate(
            {
                "model": ModelId("some/gguf-model"),
                "input": [InputMessage(role="user", content="weather in SF?")],
                "tools": [{"type": "function", "function": {"name": "get_weather"}}],
            }
        ),
    )


def _tool_result() -> dict[str, Any]:
    return {
        "choices": [
            {
                "message": {
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "function": {"name": "get_weather", "arguments": "{}"},
                        }
                    ]
                },
                "finish_reason": "tool_calls",
            }
        ]
    }


def _run_one(runner: Runner, sender: _CaptureSender, task: TextGeneration) -> TaskStatus:
    runner.current_status = RunnerReady()
    runner.task_receiver = cast("object", _OneShotReceiver([task]))  # pyright: ignore[reportAttributeAccessIssue]
    runner.main()
    return next(
        e.task_status
        for e in sender.events
        if isinstance(e, TaskStatusUpdated)
        and e.task_status in (TaskStatus.Complete, TaskStatus.Cancelled)
    )


def test_tool_request_cancelled_during_call_emits_nothing() -> None:
    cancel = _CancelReceiver()
    runner, sender = _make_runner(cancel)
    task = _tool_task()

    # The cancel arrives *while* the blocking call runs (modeled as a side effect
    # of create_chat_completion). The assembled result must be suppressed.
    def fake_ccc(**_kw: object) -> dict[str, Any]:
        cancel.push(task.task_id)
        return _tool_result()

    runner.model = SimpleNamespace(create_chat_completion=fake_ccc)
    terminal = _run_one(runner, sender, task)

    assert not any(isinstance(e, ChunkGenerated) for e in sender.events)
    assert terminal == TaskStatus.Cancelled


def test_tool_request_already_cancelled_skips_call() -> None:
    cancel = _CancelReceiver()
    runner, sender = _make_runner(cancel)
    task = _tool_task()
    cancel.push(task.task_id)  # cancelled before generation even starts

    calls = {"n": 0}

    def fake_ccc(**_kw: object) -> dict[str, Any]:
        calls["n"] += 1
        return _tool_result()

    runner.model = SimpleNamespace(create_chat_completion=fake_ccc)
    terminal = _run_one(runner, sender, task)

    assert calls["n"] == 0  # the uninterruptible call was skipped entirely
    assert not any(isinstance(e, ChunkGenerated) for e in sender.events)
    assert terminal == TaskStatus.Cancelled


def test_tool_request_not_cancelled_emits_one_tool_chunk() -> None:
    cancel = _CancelReceiver()
    runner, sender = _make_runner(cancel)
    task = _tool_task()

    def fake_ccc(**_kw: object) -> dict[str, Any]:
        return _tool_result()

    runner.model = SimpleNamespace(create_chat_completion=fake_ccc)
    terminal = _run_one(runner, sender, task)

    chunks = [e for e in sender.events if isinstance(e, ChunkGenerated)]
    assert len(chunks) == 1
    assert terminal == TaskStatus.Complete


# -- thinking tokens in usage -------------------------------------------------
# The binding reports one completion count; the runner counts the thinking
# text with the model's own tokenizer when the reply ends.


def _word_tokenizer(data: bytes, **options: object) -> list[int]:
    # Counts words, and holds the runner to the plain-text tokenizer call.
    assert options == {"add_bos": False, "special": False}
    return list(range(len(data.decode("utf-8").split())))


def _terminal_usage(sender: _CaptureSender) -> Usage | None:
    chunks = [
        e.chunk
        for e in sender.events
        if isinstance(e, ChunkGenerated)
        and isinstance(e.chunk, (TokenChunk, ToolCallChunk))
    ]
    return chunks[-1].usage


def _think_parser(**_options: object) -> ThinkTextParser:
    return ThinkTextParser()


def test_tool_path_prose_answer_reports_its_thinking_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner, sender = _make_runner(_CancelReceiver())
    task = _tool_task()

    def fake_ccc(**_kw: object) -> dict[str, Any]:
        return {
            "choices": [
                {
                    "message": {
                        "content": "no tool is needed here</think>It is sunny."
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 40, "completion_tokens": 11},
        }

    runner.model = SimpleNamespace(
        create_chat_completion=fake_ccc, tokenize=_word_tokenizer
    )
    monkeypatch.setattr(runner, "_reasoning_text_parser", _think_parser)

    assert _run_one(runner, sender, task) == TaskStatus.Complete

    usage = _terminal_usage(sender)
    assert usage is not None
    assert usage.prompt_tokens == 40
    assert usage.completion_tokens == 11
    assert usage.completion_tokens_details.reasoning_tokens == 5


def test_streamed_reply_reports_its_thinking_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner, sender = _make_runner(_CancelReceiver())
    task = TextGeneration(
        instance_id=InstanceId("i1"),
        command_id=CommandId("c1"),
        task_params=TextGenerationTaskParams.model_validate(
            {
                "model": ModelId("some/gguf-model"),
                "input": [InputMessage(role="user", content="17 times 23?")],
            }
        ),
    )

    def piece(text: str | None, finish: str | None = None) -> dict[str, Any]:
        delta = {} if text is None else {"content": text}
        return {"choices": [{"delta": delta, "finish_reason": finish}]}

    # The binding's context position: the prompt's 30 tokens when the first
    # piece arrives, one short of prompt plus reply once the reply is done.
    model = SimpleNamespace(tokenize=_word_tokenizer, n_tokens=30)

    def fake_ccc(**_kw: object) -> Iterator[dict[str, Any]]:
        def stream() -> Iterator[dict[str, Any]]:
            yield piece("seventeen times twenty")
            model.n_tokens = 39
            yield piece(" is three forty</think>")
            yield piece("391")
            yield piece(None, "stop")

        return stream()

    model.create_chat_completion = fake_ccc
    runner.model = model
    monkeypatch.setattr(runner, "_reasoning_text_parser", _think_parser)

    assert _run_one(runner, sender, task) == TaskStatus.Complete

    usage = _terminal_usage(sender)
    assert usage is not None
    assert usage.prompt_tokens == 30
    assert usage.completion_tokens == 10
    assert usage.completion_tokens_details.reasoning_tokens == 6
