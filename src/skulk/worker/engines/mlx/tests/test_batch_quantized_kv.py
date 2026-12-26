"""Real-MLX tests for BatchQuantizedKVCache and widened segmented batched prefill."""

# pyright: reportPrivateUsage=false

from typing import Protocol, cast
from unittest.mock import patch

import mlx.core as mx
import pytest
from mlx_lm.generate import BatchGenerator as MlxBatchGenerator
from mlx_lm.models import qwen3_5
from mlx_lm.models.cache import ArraysCache, KVCache
from mlx_lm.models.llama import Model as LlamaModel
from mlx_lm.models.llama import ModelArgs as LlamaModelArgs
from mlx_lm.tokenizer_utils import TokenizerWrapper

from skulk.shared.types.common import ModelId
from skulk.shared.types.mlx import Model
from skulk.shared.types.tasks import TaskId
from skulk.shared.types.text_generation import InputMessage, TextGenerationTaskParams
from skulk.worker.engines.mlx.batch_quantized_cache import (
    BatchableQuantizedKVCache,
    BatchQuantizedKVCache,
)
from skulk.worker.engines.mlx.cache import (
    MAX_SSM_SNAPSHOTS,
    KVPrefixCache,
    cache_length,
)
from skulk.worker.engines.mlx.generator import batch_generate
from skulk.worker.engines.mlx.generator.batch_generate import SkulkBatchGenerator
from skulk.worker.engines.mlx.vision import VisionProcessor


class _CacheSurface(Protocol):
    @property
    def nbytes(self) -> int: ...

    def empty(self) -> bool: ...

    def update_and_fetch(self, keys: mx.array, values: mx.array) -> object: ...


def _surface(cache: object) -> _CacheSurface:
    return cast(_CacheSurface, cache)


class _DummyTokenizer:
    has_thinking = False
    think_start = None
    last_segment = "x"

    @property
    def detokenizer(self) -> "_DummyTokenizer":
        return self

    def encode(self, prompt: str, *, add_special_tokens: bool) -> list[int]:
        assert not add_special_tokens
        return [(ord(c) % 60) + 1 for c in prompt]

    def add_token(self, token: int) -> None:
        pass

    def finalize(self) -> None:
        pass


def _tiny_llama() -> LlamaModel:
    mx.random.seed(7)
    model = LlamaModel(
        LlamaModelArgs(
            model_type="llama",
            hidden_size=128,
            num_hidden_layers=2,
            intermediate_size=256,
            num_attention_heads=2,
            num_key_value_heads=1,
            rms_norm_eps=1e-6,
            vocab_size=64,
            rope_theta=10000.0,
            tie_word_embeddings=True,
        )
    )
    mx.eval(model.parameters())
    return model


def _tiny_qwen3_5() -> qwen3_5.Model:
    mx.random.seed(11)
    model = qwen3_5.Model(
        qwen3_5.ModelArgs(
            model_type="qwen3_5",
            text_config={
                "model_type": "qwen3_5_text",
                "hidden_size": 128,
                "num_hidden_layers": 4,
                "intermediate_size": 256,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 64,
                "rms_norm_eps": 1e-6,
                "vocab_size": 64,
                "linear_conv_kernel_dim": 4,
                "linear_key_head_dim": 32,
                "linear_value_head_dim": 32,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 2,
                "full_attention_interval": 2,
                "tie_word_embeddings": True,
            },
        )
    )
    mx.eval(model.parameters())
    return model


def _task(
    *,
    temperature: float = 0.0,
    repetition_penalty: float | None = None,
    max_output_tokens: int = 8,
) -> TextGenerationTaskParams:
    return TextGenerationTaskParams(
        model=ModelId("test"),
        input=[InputMessage(role="user", content="text")],
        temperature=temperature,
        repetition_penalty=repetition_penalty,
        max_output_tokens=max_output_tokens,
    )


def _drain(engine: SkulkBatchGenerator, *, max_steps: int = 60) -> dict[int, list[int]]:
    out: dict[int, list[int]] = {}
    for _ in range(max_steps):
        if not engine.has_work:
            return out
        for uid, response in engine.step():
            out.setdefault(uid, []).append(response.token)
    pytest.fail("BatchGenerator did not drain")


@pytest.mark.parametrize("bits", [8, 6, 4, 3, 2])
def test_batch_quantized_kv_cache_ops_and_memory_savings(bits: int) -> None:
    """Verify merge/extend/filter/extract/update_and_fetch across all MLX bit widths."""
    c1 = BatchableQuantizedKVCache(group_size=64, bits=bits)
    c2 = BatchableQuantizedKVCache(group_size=64, bits=bits)
    fp16 = KVCache()

    # Use head_dim=128 so 3-bit and 6-bit packed word widths exercise non-power-of-2 packing.
    k1 = mx.random.normal((1, 2, 16, 128), dtype=mx.float16)
    v1 = mx.random.normal((1, 2, 16, 128), dtype=mx.float16)
    k2 = mx.random.normal((1, 2, 10, 128), dtype=mx.float16)
    v2 = mx.random.normal((1, 2, 10, 128), dtype=mx.float16)
    _surface(c1).update_and_fetch(k1, v1)
    _surface(c2).update_and_fetch(k2, v2)
    _surface(fp16).update_and_fetch(k1, v1)

    assert c1.size() == 16
    assert _surface(c1).nbytes < _surface(fp16).nbytes

    # Also exercise fresh BatchQuantizedKVCache.update_and_fetch directly for this bit width.
    fresh_batch = BatchQuantizedKVCache([0, 0], group_size=64, bits=bits)
    kb = mx.random.normal((2, 2, 4, 128), dtype=mx.float16)
    vb = mx.random.normal((2, 2, 4, 128), dtype=mx.float16)
    qk, qv = fresh_batch.update_and_fetch(kb, vb)
    assert qk[0].shape == (2, 2, 4, (128 * bits) // 32)
    assert qv[0].shape == (2, 2, 4, (128 * bits) // 32)

    merged = BatchableQuantizedKVCache.merge([c1, c2])
    assert isinstance(merged, BatchQuantizedKVCache)
    assert merged.size() == 16
    assert merged.bits == bits
    assert merged.left_padding.tolist() == [0, 6]

    # Extend with an empty batch cache and filter down, then empty-filter safely.
    empty_batch = BatchQuantizedKVCache([0], group_size=64, bits=bits)
    merged.extend(empty_batch)
    assert merged.left_padding.tolist() == [0, 6, 16]

    extracted_1 = merged.extract(1)
    assert isinstance(extracted_1, BatchableQuantizedKVCache)
    assert extracted_1.offset == 10
    extracted_empty = merged.extract(2)
    assert _surface(extracted_empty).empty()

    merged.filter([1])
    assert merged.size() == 10
    assert merged.left_padding.tolist() == [0]

    merged.filter([])
    assert merged.empty()
    assert merged.size() == 0

    with pytest.raises(ValueError, match="mismatched quantization settings"):
        BatchQuantizedKVCache.merge(
            [
                BatchableQuantizedKVCache(group_size=64, bits=8),
                BatchableQuantizedKVCache(group_size=64, bits=4),
            ]
        )


@pytest.mark.parametrize("bits", [8, 4])
def test_llama_batched_quantized_kv_matches_single_sequence_and_reuses_prefix(
    bits: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Staggered B=4 quantized KV batch matches solo decode and hits prefix cache."""
    model = _tiny_llama()
    prompts = ["abcdefghi", "klmnopqrstuvwx", "abcdxyz", "mnopqrstuvw"]

    with (
        patch("skulk.worker.engines.mlx.cache.KV_CACHE_BACKEND", "mlx_quantized"),
        patch("skulk.worker.engines.mlx.cache.KV_CACHE_BITS", bits),
    ):
        solo: dict[int, list[int]] = {}
        for idx, p in enumerate(prompts):
            eng = SkulkBatchGenerator(
                cast(Model, cast(object, model)),
                cast(TokenizerWrapper, cast(object, _DummyTokenizer())),
                None,
                None,
            )
            try:
                uid = eng.submit(TaskId(), _task(), p)
                solo[idx] = _drain(eng)[uid]
            finally:
                eng.close()

        store = KVPrefixCache(None)
        monkeypatch.setattr(store, "get_memory_used_percentage", lambda: 0.0)
        eng = SkulkBatchGenerator(
            cast(Model, cast(object, model)),
            cast(TokenizerWrapper, cast(object, _DummyTokenizer())),
            None,
            store,
        )
        try:
            u0 = eng.submit(TaskId(), _task(), prompts[0])
            u1 = eng.submit(TaskId(), _task(), prompts[1])
            batched: dict[int, list[int]] = {u0: [], u1: []}
            for _ in range(2):
                for uid, resp in eng.step():
                    batched[uid].append(resp.token)
            u2 = eng.submit(TaskId(), _task(), prompts[2])
            u3 = eng.submit(TaskId(), _task(), prompts[3])
            batched[u2] = []
            batched[u3] = []
            for _ in range(60):
                if not eng.has_work:
                    break
                for uid, resp in eng.step():
                    batched[uid].append(resp.token)
            assert not eng.has_work
            for idx, uid in enumerate((u0, u1, u2, u3)):
                assert batched[uid] == solo[idx]

            # Exact prefix hit on quantized cache reuses saved quantized prefix.
            assert store.prompts
            assert all(
                isinstance(c, BatchableQuantizedKVCache) for c in store.caches[0]
            )
            u_hit = eng.submit(TaskId(), _task(), prompts[0])
            assert eng._active_tasks[u_hit].prefix_hit_length == len(prompts[0]) - 1
            assert _drain(eng)[u_hit] == solo[0]
        finally:
            eng.close()


@pytest.mark.parametrize("kv_backend,bits", [("default", None), ("mlx_quantized", 8)])
def test_hybrid_qwen3_5_batched_prefill_with_vision_processor_and_prefix_reuse(
    kv_backend: str,
    bits: int | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hybrid ArraysCache+KVCache/Quantized models batch text prefill even with vision_processor set."""
    model = _tiny_qwen3_5()
    assert any(isinstance(c, ArraysCache) for c in model.make_cache())
    prompts = ["abcdefghij", "klmnopqrstuvw", "abcdefghXYZ", "pqrstuvwxyz"]

    def _forbid_sync_prefill(*args: object, **kwargs: object) -> None:
        raise AssertionError(
            "text-only hybrid request should use segmented batched prefill"
        )

    monkeypatch.setattr(batch_generate, "prefill", _forbid_sync_prefill)

    with (
        patch("skulk.worker.engines.mlx.cache.KV_CACHE_BACKEND", kv_backend),
        patch("skulk.worker.engines.mlx.cache.KV_CACHE_BITS", bits),
    ):
        solo: dict[int, list[int]] = {}
        for idx, p in enumerate(prompts):
            gen = MlxBatchGenerator(model, stop_tokens=[], prefill_step_size=4)
            try:
                toks = _DummyTokenizer().encode(p, add_special_tokens=False)
                cache = [
                    BatchableQuantizedKVCache(group_size=64, bits=bits)
                    if (
                        kv_backend == "mlx_quantized"
                        and bits is not None
                        and isinstance(c, KVCache)
                    )
                    else c
                    for c in model.make_cache()
                ]
                (uid,) = gen.insert_segments(
                    [[toks[:-1], toks[-1:]]], max_tokens=[8], caches=[cache]
                )
                out: list[int] = []
                while True:
                    pr, gr = gen.next()
                    for r in gr:
                        out.append(r.token)
                    if not pr and not gr:
                        break
                solo[idx] = out
            finally:
                gen.close()

        store = KVPrefixCache(None)
        monkeypatch.setattr(store, "get_memory_used_percentage", lambda: 0.0)
        # Non-None vision_processor must not block text-only batched prefill.
        eng = SkulkBatchGenerator(
            cast(Model, cast(object, model)),
            cast(TokenizerWrapper, cast(object, _DummyTokenizer())),
            None,
            store,
            vision_processor=cast(VisionProcessor, object()),
        )
        try:
            uids = [eng.submit(TaskId(), _task(), p) for p in prompts]
            batched = _drain(eng)
            for idx, uid in enumerate(uids):
                assert batched[uid] == solo[idx]

            # Saved SSM snapshots allow follow-up exact & prefix reuse (including assistant tokens).
            assert len(store.prompts) == len(prompts)
            assert store._snapshots[0] is not None
            assert cache_length(store.caches[0]) == len(prompts[0]) + len(solo[0])

            u_hit = eng.submit(TaskId(), _task(), prompts[0])
            assert eng._active_tasks[u_hit].prefix_hit_length == len(prompts[0]) - 1
            assert _drain(eng)[u_hit] == solo[0]
        finally:
            eng.close()


def test_segmented_prefill_preserves_prefix_history_for_repetition_penalty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-zero temperature and repetition_penalty use segmented prefill with full history."""
    model = _tiny_llama()
    store = KVPrefixCache(None)
    monkeypatch.setattr(store, "get_memory_used_percentage", lambda: 0.0)

    def _forbid_sync_prefill(*args: object, **kwargs: object) -> None:
        raise AssertionError("sampling/repetition_penalty should use segmented prefill")

    monkeypatch.setattr(batch_generate, "prefill", _forbid_sync_prefill)

    eng = SkulkBatchGenerator(
        cast(Model, cast(object, model)),
        cast(TokenizerWrapper, cast(object, _DummyTokenizer())),
        None,
        store,
    )
    try:
        # Warm prefix cache first.
        u0 = eng.submit(TaskId(), _task(temperature=0.7), "abcdefghij")
        assert len(_drain(eng)[u0]) == 8

        # Follow-up shares prefix and uses repetition_penalty: verify full token
        # history (cached prefix + newly prefilled suffix) is seeded into BatchGenerator.
        prompt2 = "abcdefghijXYZ"
        u1 = eng.submit(
            TaskId(),
            _task(temperature=0.7, repetition_penalty=1.2),
            prompt2,
        )
        assert eng._active_tasks[u1].prefix_hit_length == len("abcdefghij")
        # Inspect queued unprocessed sequence's all_tokens before stepping.
        queued = list(eng._mlx_gen._unprocessed_sequences)
        assert len(queued) == 1
        seeded_prefix = cast(list[int], cast(object, queued[0][4]))
        expected_prefix = _DummyTokenizer().encode(
            "abcdefghij", add_special_tokens=False
        )
        assert seeded_prefix == expected_prefix
        assert len(_drain(eng)[u1]) == 8
    finally:
        eng.close()


def test_segmented_prefill_bounds_intermediate_ssm_snapshots_incrementally(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Intermediate SSM snapshots stay bounded during long segmented prefills."""
    model = _tiny_qwen3_5()
    store = KVPrefixCache(None)
    monkeypatch.setattr(store, "get_memory_used_percentage", lambda: 0.0)
    eng = SkulkBatchGenerator(
        cast(Model, cast(object, model)),
        cast(TokenizerWrapper, cast(object, _DummyTokenizer())),
        None,
        store,
    )
    try:
        uid = eng.submit(TaskId(), _task(max_output_tokens=2), "abcdefghij")
        state = eng._active_tasks[uid]
        assert state.prefill is not None
        fake_cache = model.make_cache()
        fake_k = mx.zeros((1, 1, 1, 64), dtype=mx.float16)
        fake_v = mx.zeros((1, 1, 1, 64), dtype=mx.float16)

        def fake_extract(uids: list[int]) -> dict[int, tuple[object, list[int]]]:
            return {uids[0]: (fake_cache, [])}

        monkeypatch.setattr(eng._mlx_gen, "extract_cache", fake_extract)
        total = 32 * 512
        for seg_idx in range(1, 31):
            processed = seg_idx * 512
            for layer in fake_cache:
                if isinstance(layer, KVCache):
                    layer.offset = processed
                    layer.keys = fake_k
                    layer.values = fake_v
            eng._record_prefill(uid, processed, total)
            assert state.prefill is not None
            assert len(state.prefill.ssm_snapshots) <= MAX_SSM_SNAPSHOTS
    finally:
        eng.close()
