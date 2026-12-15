"""Token matching for MLX prompt-cache lookup."""

import mlx.core as mx
import pytest
from mlx_lm.models.cache import KVCache

from skulk.shared.types.mlx import Model
from skulk.worker.engines.mlx.cache import KVPrefixCache, get_prefix_length
from skulk.worker.engines.mlx.vision import MediaRegion


@pytest.mark.parametrize("mismatch", [0, 1, 16_383, 16_384, 16_385, 32_768, 32_769])
def test_first_difference_in_strided_prompts(mismatch: int) -> None:
    """Find one changed token even when the rest of a long prompt matches."""
    size = 32_769
    query = mx.arange(2 * size)[::2]
    positions = mx.arange(size)
    cached = mx.where(positions == mismatch, -1, 2 * positions)
    assert get_prefix_length(query, cached) == mismatch
    assert get_prefix_length(cached, query) == mismatch


@pytest.mark.parametrize("dtype", [mx.int32, mx.uint32, mx.int64, mx.uint64])
def test_unequal_lengths_stop_at_shorter_prompt(dtype: mx.Dtype) -> None:
    """An unevaluated continuation cannot extend a match past the shared tokens."""
    shared = mx.arange(16_387, dtype=dtype)
    longer = mx.concatenate([shared, shared[:10]])
    assert get_prefix_length(shared, longer) == len(shared)
    assert get_prefix_length(longer, shared) == len(shared)


def test_nonstandard_inputs_keep_mlx_comparison_semantics() -> None:
    """Mixed precision and bfloat16 require MLX's own promotion and comparison."""
    query = mx.array([16_777_217, 2, 3], dtype=mx.int32)
    cached = mx.array([16_777_216, 4, 3], dtype=mx.float32)
    expected = 1 if mx.equal(query, cached)[0].item() else 0
    assert get_prefix_length(query, cached) == expected
    assert get_prefix_length(query.astype(mx.bfloat16), cached.astype(mx.bfloat16)) == 1


def test_media_validation_precedes_best_match_and_tie_breaking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject a stale image even on an exact token hit and keep the first valid tie."""
    cache = KVPrefixCache(None)
    monkeypatch.setattr(cache, "get_memory_used_percentage", lambda: 0.0)
    query = mx.arange(20)
    current = MediaRegion("current", 3, 7)
    for index in range(3):
        tokens = (
            query if index == 0 else mx.concatenate([query[:15], query[15:] + index])
        )
        region = MediaRegion("stale", 3, 7) if index == 0 else current
        layer = KVCache()
        data = mx.full((1, 1, 20, 1), index)
        layer.state = (data, data, len(tokens))
        cache.add_kv_cache(tokens, [layer], media_regions=[region])

    restored, suffix, selected = cache.get_kv_cache(Model(), query, [current])
    assert selected == 1
    assert mx.array_equal(suffix, query[15:])
    assert isinstance(restored[0], KVCache)
    keys, _ = restored[0].keys_and_values()
    assert mx.array_equal(keys, mx.ones((1, 1, 15, 1), dtype=keys.dtype))
