"""Completed MLX requests must not stay reachable from cancellation tracking."""

# pyright: reportPrivateUsage=false

import gc
import weakref
from collections.abc import Iterator
from typing import cast
from unittest.mock import Mock

import pytest
from jinja2.exceptions import TemplateError
from mlx_lm.tokenizer_utils import TokenizerWrapper

from skulk.shared.types.chunks import ErrorChunk
from skulk.shared.types.common import CommandId, ModelId
from skulk.shared.types.events import ChunkGenerated, Event
from skulk.shared.types.mlx import Model
from skulk.shared.types.tasks import TaskId, TextGeneration
from skulk.shared.types.text_generation import InputMessage, TextGenerationTaskParams
from skulk.shared.types.worker.instances import InstanceId
from skulk.shared.types.worker.runner_response import GenerationResponse
from skulk.utils.channels import MpReceiver, MpSender
from skulk.worker.runner.llm_inference import batch_generator as runner


def _request() -> TextGeneration:
    return TextGeneration(
        task_id=TaskId(),
        command_id=CommandId(),
        instance_id=InstanceId("test"),
        task_params=TextGenerationTaskParams(
            model=ModelId("test"),
            input=[InputMessage(role="user", content="prompt")],
            bench=True,
        ),
    )


def _response() -> GenerationResponse:
    return GenerationResponse(text="ok", token=1, finish_reason="length", usage=None)


def _sequential(**kwargs: object) -> Iterator[GenerationResponse]:
    yield _response()


class _Engine:
    """Substitute just the MLX calls. Leave the runner's task lifecycle intact."""

    has_work = False

    def __init__(self, **kwargs: object) -> None:
        pass

    def submit(self, **kwargs: object) -> int:
        """Admit a single simulated request and return its engine ID."""
        self.has_work = True
        return 1

    def step(self) -> list[tuple[int, GenerationResponse]]:
        """Complete the simulated request in one step."""
        self.has_work = False
        return [(1, _response())]


def _render(*args: object, **kwargs: object) -> str:
    return "prompt"


def _log(*args: object, **kwargs: object) -> None:
    pass


def _runner(
    monkeypatch: pytest.MonkeyPatch, batch: bool
) -> runner.BatchGenerator | runner.SequentialGenerator:
    monkeypatch.setattr(runner, "SkulkBatchGenerator", _Engine)
    monkeypatch.setattr(runner, "mlx_generate", _sequential)
    monkeypatch.setattr(runner, "apply_chat_template", _render)
    monkeypatch.setattr(runner, "log_request_shape", _log)
    cls = runner.BatchGenerator if batch else runner.SequentialGenerator
    return cls(
        model=Model(),
        tokenizer=cast(TokenizerWrapper, object()),
        group=None,
        kv_prefix_cache=None,
        tool_parser=None,
        model_card=None,
        model_id=ModelId("test"),
        device_rank=0,
        cancel_receiver=cast(MpReceiver[TaskId], Mock(collect=list)),
        event_sender=cast(MpSender[Event], Mock()),
    )


@pytest.mark.parametrize("batch", [False, True])
def test_completed_requests_are_released(
    monkeypatch: pytest.MonkeyPatch, batch: bool
) -> None:
    """Normal completion releases the payload even with an outstanding cancel."""
    engine = _runner(monkeypatch, batch)
    refs: list[weakref.ReferenceType[TextGeneration]] = []
    for _ in range(8):
        task = _request()
        refs.append(weakref.ref(task))
        engine.submit(task)
        engine._maybe_cancel.append(task)
        terminal = list(engine.step())
        if not batch:
            terminal.extend(engine.step())
        assert sum(isinstance(out, runner.Finished) for _, out in terminal) == 1
        del task
    gc.collect()
    assert not engine._all_tasks
    assert not engine._maybe_cancel
    assert all(ref() is None for ref in refs)


@pytest.mark.parametrize("batch", [False, True])
def test_rejected_requests_are_released(
    monkeypatch: pytest.MonkeyPatch, batch: bool
) -> None:
    """Oversize prompts fail before the first token without leaking the task."""

    def reject(**kwargs: object) -> int:
        raise runner.ContextLengthExceededError(
            prompt_tokens=10, requested_max_output_tokens=1, context_token_limit=4
        )

    def generate(**kwargs: object) -> Iterator[GenerationResponse]:
        reject()
        yield _response()

    engine = _runner(monkeypatch, batch)
    if isinstance(engine, runner.BatchGenerator):
        monkeypatch.setattr(engine._mlx_gen, "submit", reject)
    else:
        monkeypatch.setattr(runner, "mlx_generate", generate)
    task = _request()
    engine.submit(task)
    assert any(isinstance(out, runner.Finished) for _, out in engine.step())
    assert not engine._all_tasks


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize(
    "refusal",
    [
        TemplateError("No user query found in messages."),
        # How the formats written in Python refuse, and very deep arguments.
        AssertionError("No user query found in messages."),
        NotImplementedError("No user query found in messages."),
        RecursionError("No user query found in messages."),
    ],
)
def test_messages_the_format_refuses_do_not_stop_the_model(
    monkeypatch: pytest.MonkeyPatch, batch: bool, refusal: Exception
) -> None:
    """A chat template may refuse a conversation; the next request is served."""

    def refuse(*args: object, **kwargs: object) -> str:
        raise refusal

    engine = _runner(monkeypatch, batch)
    sent = cast(Mock, cast(Mock, engine.event_sender).send)
    monkeypatch.setattr(runner, "apply_chat_template", refuse)
    refused = _request()
    engine.submit(refused)

    ended = list(engine.step())

    assert [(tid, type(out)) for tid, out in ended] == [
        (refused.task_id, runner.Finished)
    ]
    event = cast(ChunkGenerated, sent.call_args.args[0])
    assert isinstance(event.chunk, ErrorChunk)
    assert "No user query found in messages." in event.chunk.error_message
    assert not engine._all_tasks

    monkeypatch.setattr(runner, "apply_chat_template", _render)
    served = _request()
    engine.submit(served)
    results = list(engine.step())
    if not batch:
        results.extend(engine.step())
    assert any(
        tid == served.task_id and isinstance(out, runner.Finished)
        for tid, out in results
    )


def test_half_an_emoji_from_a_tool_call_is_repaired_in_the_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """It hides in the arguments' own JSON, and no tokenizer accepts it."""

    def render(*args: object, **kwargs: object) -> str:
        return "call cut \ud83d"

    monkeypatch.setattr(runner, "apply_chat_template", render)

    prompt = runner._render_prompt(
        cast(TokenizerWrapper, object()), _request().task_params, None
    )

    assert prompt == "call cut \ufffd"


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize(
    "asked",
    [
        {"temperature": -1.0},
        {"temperature": float("nan")},
        {"min_p": 2.0},
        {"repetition_penalty": -1.0},
        {"top_logprobs": -5},
    ],
)
def test_impossible_sampling_ends_only_that_request(
    monkeypatch: pytest.MonkeyPatch, batch: bool, asked: dict[str, float]
) -> None:
    """The sampler raises on these, which used to stop the runner."""
    engine = _runner(monkeypatch, batch)
    task = _request()
    task = task.model_copy(
        update={"task_params": task.task_params.model_copy(update=asked)}
    )
    engine.submit(task)

    assert [(tid, type(out)) for tid, out in engine.step()] == [
        (task.task_id, runner.Finished)
    ]


def test_seed_and_top_k_are_brought_into_the_engines_range() -> None:
    """A seed of -1 commonly means "any", and a huge top_k means no limit."""
    params = _request().task_params
    asked = params.model_copy(update={"seed": -1, "top_k": 2**40})

    usable = runner._usable_sampling(asked, 1000)

    assert (usable.seed, usable.top_k) == (2**64 - 1, 0)
    huge = params.model_copy(update={"seed": 2**64 + 7})
    assert runner._usable_sampling(huge, 1000).seed == 7
    assert runner._usable_sampling(params, 1000) is params


@pytest.mark.parametrize(("asked", "used"), [(20_000, 20_000), (32_000, 0)])
def test_top_k_is_kept_until_it_reaches_the_vocabulary(asked: int, used: int) -> None:
    """A large limit still excludes tokens on a model that has more of them."""
    tokenizer = cast(TokenizerWrapper, cast(object, Mock(vocab_size=32_000)))
    params = _request().task_params.model_copy(update={"top_k": asked})

    usable = runner._usable_sampling(params, runner._vocabulary_size(tokenizer))

    assert usable.top_k == used


def test_cancel_retains_other_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    """One cancellation cannot make a concurrent request uncancellable."""
    engine = _runner(monkeypatch, True)
    assert isinstance(engine, runner.BatchGenerator)
    task, other = _request(), _request()
    engine.submit(task)
    monkeypatch.setattr(engine._mlx_gen, "step", list)
    monkeypatch.setattr(engine._mlx_gen, "cancel", Mock(), raising=False)
    assert not list(engine.step())
    engine.submit(other)
    engine._maybe_cancel.extend([task, other])
    engine._cancelled_tasks.add(task.task_id)
    assert [tid for tid, _ in engine._apply_cancellations()] == [task.task_id]
    assert engine._all_tasks == {other.task_id: other}
    assert engine._maybe_cancel == [other]


def test_dual_mode_releases_completed_and_cancelled_requests() -> None:
    """Retire both destinations while keeping metadata for the terminal chunk."""
    from skulk.worker.runner.llm_inference.tests.test_dual_mode_generator import (
        _dual,
        _task,
    )

    dual, text, vision, cancel_sender, _, _ = _dual()
    active = _task("active")
    queued = _task("queued", vision=True)
    dual.submit(active)
    dual.submit(queued)
    assert not list(dual.step())
    cancel_sender.send(queued.task_id)
    assert [tid for tid, _ in dual.step()] == [queued.task_id]
    assert dual._all_tasks == {active.task_id: active}
    assert not vision.submitted
    text.completed.append(active.task_id)
    assert [tid for tid, _ in dual.step()] == [active.task_id]
    assert not dual._all_tasks
    assert not dual._maybe_cancel
    assert dual.batches_for(active.task_id)
