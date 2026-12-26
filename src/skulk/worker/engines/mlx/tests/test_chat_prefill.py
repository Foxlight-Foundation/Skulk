"""Local text prefill using real MLX layers and no downloaded weights."""

# pyright: reportPrivateUsage=false

from collections.abc import Iterator
from typing import cast

import mlx.core as mx
import pytest
from mlx_lm.models.llama import Model as LlamaModel
from mlx_lm.models.llama import ModelArgs
from mlx_lm.tokenizer_utils import TokenizerWrapper

from skulk.shared.types.common import ModelId
from skulk.shared.types.mlx import Model
from skulk.shared.types.tasks import TaskId
from skulk.shared.types.text_generation import InputMessage, TextGenerationTaskParams
from skulk.worker.engines.mlx.cache import KVPrefixCache, cache_length
from skulk.worker.engines.mlx.generator import batch_generate, generate
from skulk.worker.engines.mlx.generator.batch_generate import SkulkBatchGenerator


class _Tokens:
    has_thinking = False
    think_start = None
    last_segment = "x"

    @property
    def detokenizer(self) -> "_Tokens":
        return self

    def encode(self, prompt: str, *, add_special_tokens: bool) -> list[int]:
        assert not add_special_tokens
        return [ord(c) % 64 for c in prompt]

    def add_token(self, token: int) -> None:
        pass

    def finalize(self) -> None:
        pass


def _task() -> TextGenerationTaskParams:
    return TextGenerationTaskParams(
        model=ModelId("test"),
        input=[InputMessage(role="user", content="text")],
        temperature=0.0,
        max_output_tokens=12,
    )


@pytest.fixture
def engine(monkeypatch: pytest.MonkeyPatch) -> Iterator[SkulkBatchGenerator]:
    def no_pressure() -> float:
        return 0.0

    model = LlamaModel(
        ModelArgs(
            model_type="llama",
            hidden_size=32,
            num_hidden_layers=1,
            intermediate_size=64,
            num_attention_heads=2,
            num_key_value_heads=1,
            rms_norm_eps=1e-6,
            vocab_size=64,
            rope_theta=10000.0,
            tie_word_embeddings=True,
        )
    )
    store = KVPrefixCache(None)
    monkeypatch.setattr(store, "get_memory_used_percentage", no_pressure)
    batch = SkulkBatchGenerator(
        cast(Model, cast(object, model)),
        cast(TokenizerWrapper, cast(object, _Tokens())),
        None,
        store,
    )
    try:
        yield batch
    finally:
        batch.close()


def _drain(engine: SkulkBatchGenerator) -> dict[int, list[int]]:
    out: dict[int, list[int]] = {}
    for _ in range(40):
        if not engine.has_work:
            return out
        for uid, response in engine.step():
            out.setdefault(uid, []).append(response.token)
            if response.finish_reason:
                assert response.usage is not None
                assert response.usage.completion_tokens == len(out[uid])
    pytest.fail("did not drain the batch")


def test_save_only_prompt_and_reuse_exact_hit(engine: SkulkBatchGenerator) -> None:
    """Completed generations retain prompt + assistant tokens while reusing exact prompt hits."""
    prompt = "abcdefghi"
    first = engine.submit(TaskId(), _task(), prompt)
    tokens = _drain(engine)[first]
    store = engine.kv_prefix_cache
    assert store is not None
    assert cache_length(store.caches[0]) == len(prompt) + len(tokens)
    second = engine.submit(TaskId(), _task(), prompt)
    assert engine._active_tasks[second].prefix_hit_length == len(prompt) - 1
    assert _drain(engine)[second] == tokens

    # Multi-turn follow-up reuses both the prompt AND the generated assistant turn.
    assistant_text = "".join(chr(t) for t in tokens)
    third = engine.submit(TaskId(), _task(), prompt + assistant_text + "next")
    assert engine._active_tasks[third].prefix_hit_length == len(prompt) + len(tokens)
    _drain(engine)


@pytest.mark.parametrize("cancel", [False, True])
def test_prefill_shares_steps_and_cancels_cleanly(
    engine: SkulkBatchGenerator, cancel: bool
) -> None:
    """An existing reply keeps decoding and partial prefixes never enter the store."""
    first = engine.submit(TaskId(), _task(), "abcde")
    for _ in range(5):
        if engine.step():
            break
    assert engine._active_tasks[first].completion_tokens == 1
    progress: list[tuple[int, int]] = []

    def report(done: int, total: int) -> None:
        progress.append((done, total))

    long = engine.submit(TaskId(), _task(), "z" * 1101, on_prefill_progress=report)
    assert [uid for uid, _ in engine.step()] == [first]
    assert progress == [(0, 1100), (512, 1100)]
    store = engine.kv_prefix_cache
    assert store is not None and len(store.prompts) == 1
    if cancel:
        engine.cancel([long])
    result = _drain_remaining(engine)
    assert result[first] == 10
    if cancel:
        assert long not in result
        assert len(store.prompts) == 1
    else:
        assert result[long] == 12
        assert progress[-2:] == [(1024, 1100), (1100, 1100)]
        assert cache_length(store.caches[1]) == 1101 + 12


def _drain_remaining(engine: SkulkBatchGenerator) -> dict[int, int]:
    counts: dict[int, int] = {}
    for _ in range(40):
        if not engine.has_work:
            return counts
        for uid, _ in engine.step():
            counts[uid] = counts.get(uid, 0) + 1
    pytest.fail("did not drain the batch")


def test_interleaved_eviction_cannot_replace_a_different_prefix(
    engine: SkulkBatchGenerator,
) -> None:
    """An index captured at admission can point to a different entry by completion."""
    store = engine.kv_prefix_cache
    assert store is not None
    engine.submit(TaskId(), _task(), "a" * 1050 + "first")
    _drain(engine)
    engine.submit(TaskId(), _task(), "a" * 1050 + "second")
    store.clear()
    other = mx.array([1, 2, 3])
    store.add_kv_cache(other, [])
    _drain(engine)
    assert len(store.prompts) == 2
    assert store.prompts[0] is other


def test_stop_marker_spanning_tokens_uses_only_a_suffix(
    engine: SkulkBatchGenerator,
) -> None:
    """Each token here emits x. Match the first three without leaking any of them."""
    task = _task().model_copy(update={"stop": ["xxx", "zz"]})
    uid = engine.submit(TaskId(), task, "abcdef")
    responses = [
        response
        for _ in range(40)
        if engine.has_work
        for sent_uid, response in engine.step()
        if sent_uid == uid
    ]
    assert "".join(response.text for response in responses) == ""
    assert responses[-1].finish_reason == "stop"
    assert responses[-1].usage is not None
    assert responses[-1].usage.completion_tokens == 3
    assert not engine.has_work


def test_missing_snapshot_does_not_fail_generation(
    engine: SkulkBatchGenerator, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An optional cache miss must still deliver the answer and its prefill trace."""
    from skulk.shared.tracing import begin_trace_session, pop_trace_session

    def missing(uids: list[int]) -> dict[int, object]:
        return {}

    monkeypatch.setattr(engine._mlx_gen, "extract_cache", missing)
    task_id = TaskId()
    begin_trace_session(
        task_id, rank=0, node_id="local", model_id="test", task_kind="text"
    )
    try:
        uid = engine.submit(task_id, _task(), "example")
        assert len(_drain(engine)[uid]) == 12
        assert engine.kv_prefix_cache is not None
        assert not engine.kv_prefix_cache.prompts
    finally:
        events = pop_trace_session(task_id)
    assert sum(event.name == "prefill" for event in events) == 1


def test_bench_keeps_the_original_prefill(
    engine: SkulkBatchGenerator,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bench mode keeps the synchronous prefill path."""

    class FallbackError(Exception):
        pass

    def stop(*args: object, **kwargs: object) -> None:
        raise FallbackError

    monkeypatch.setattr(batch_generate, "prefill", stop)
    with pytest.raises(FallbackError):
        engine.submit(TaskId(), _task().model_copy(update={"bench": True}), "abcde")


@pytest.mark.parametrize(
    "field,value", [("temperature", 0.7), ("repetition_penalty", 1.1)]
)
def test_sampling_and_repetition_penalty_use_segmented_prefill(
    engine: SkulkBatchGenerator,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: float,
) -> None:
    """Non-zero temperature and repetition_penalty now share segmented prefill."""

    def stop(*args: object, **kwargs: object) -> None:
        raise AssertionError("should not fall back to synchronous prefill")

    monkeypatch.setattr(batch_generate, "prefill", stop)
    uid = engine.submit(TaskId(), _task().model_copy(update={field: value}), "abcde")
    assert len(_drain(engine)[uid]) == 12


def test_system_token_count_only_when_it_can_change_update(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep the 1,000-token, half-prompt and system-length boundaries."""
    calls: list[int] = []

    def count(task: TextGenerationTaskParams, tokenizer: TokenizerWrapper) -> int:
        calls.append(1)
        return 1100

    monkeypatch.setattr(generate, "system_prompt_token_count", count)
    task, tokenizer = _task(), cast(TokenizerWrapper, cast(object, _Tokens()))
    assert not generate.should_update_prefix_cache(999, 1.0, task, tokenizer)
    assert not generate.should_update_prefix_cache(1100, 0.499, task, tokenizer)
    assert not calls
    assert not generate.should_update_prefix_cache(1000, 0.5, task, tokenizer)
    assert generate.should_update_prefix_cache(1100, 0.5, task, tokenizer)
    assert len(calls) == 2
