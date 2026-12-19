"""Prefix reuse must preserve the parent without inheriting its unused capacity."""

from collections.abc import Callable
from typing import cast

import mlx.core as mx
import pytest
from mlx_lm.models.cache import KVCache

from skulk.shared.types.mlx import Model
from skulk.worker.engines.mlx.cache import KVPrefixCache


def _write(cache: KVCache, tokens: mx.array, heads: int) -> None:
    # Give keys and values different widths to catch slicing the wrong axis.
    keys = mx.broadcast_to(tokens.reshape(1, 1, -1, 1), (1, heads, len(tokens), 2))
    values = -keys[..., :1]
    update = cast(Callable[[mx.array, mx.array], object], cache.update_and_fetch)
    update(keys, values)
    mx.eval(cache.keys, cache.values)


def _check(cache: KVCache, tokens: mx.array, capacity: int) -> None:
    keys, values, offset = cache.state
    assert offset == len(tokens)
    assert keys is not None and keys.shape[2] == capacity
    assert values is not None and values.shape[2] == capacity
    live_keys, live_values = cache.keys_and_values()
    assert mx.array_equal(
        live_keys, mx.broadcast_to(tokens[None, None, :, None], live_keys.shape)
    )
    assert mx.array_equal(
        live_values, mx.broadcast_to(-tokens[None, None, :, None], live_values.shape)
    )


@pytest.mark.parametrize("heads", [1, 4])
@pytest.mark.parametrize(("length", "capacity"), [(256, 256), (257, 512)])
def test_short_branches_only_keep_needed_blocks(
    heads: int, length: int, capacity: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Diverging continuations keep independent values and grow past a block boundary."""
    prefixes = KVPrefixCache(None)
    # Keep the parent resident even on a test host under memory pressure.
    monkeypatch.setattr(prefixes, "get_memory_used_percentage", lambda: 0.0)
    original = mx.arange(8192)
    parent = KVCache()
    _write(parent, original, heads)
    prefixes.add_kv_cache(original, [parent])
    for start in (10000, 20000):
        branch = mx.concatenate([original[:32], mx.arange(start, start + length - 32)])
        restored, suffix, index = prefixes.get_kv_cache(Model(), branch)
        assert index == 0 and mx.array_equal(suffix, branch[32:])
        layer = restored[0]
        assert isinstance(layer, KVCache)
        _check(layer, branch[:32], capacity)
        _write(layer, suffix, heads)
        _check(layer, branch, capacity)
        prefixes.add_kv_cache(branch, restored)
        _write(layer, mx.array([12345]), heads)
        _check(layer, mx.concatenate([branch, mx.array([12345])]), 512)

    assert len(prefixes.caches) == 3
    for prompt, stored in zip(prefixes.prompts, prefixes.caches, strict=True):
        layer = stored[0]
        assert isinstance(layer, KVCache)
        _check(layer, prompt, 8192 if len(prompt) == 8192 else capacity)


def test_cache_subclass_keeps_its_own_storage_policy() -> None:
    """Custom caches can implement different backing layouts and growth rules."""

    class CustomCache(KVCache):
        pass

    original = mx.arange(1024)
    parent = CustomCache()
    _write(parent, original, 1)
    prefixes = KVPrefixCache(None)
    prefixes.add_kv_cache(original, [parent])
    restored, _, _ = prefixes.get_kv_cache(Model(), original[:33])
    assert isinstance(restored[0], CustomCache)
    _check(restored[0], original[:32], 1024)


@pytest.mark.parametrize("heads", [1, 4])
@pytest.mark.parametrize(("length", "capacity"), [(81, 81), (128, 128), (129, 256)])
def test_short_snapshot_can_grow_independently(
    heads: int, length: int, capacity: int
) -> None:
    prefixes = KVPrefixCache(None)
    original = mx.arange(length)
    live = KVCache()
    _write(live, original, heads)
    prefixes.add_kv_cache(mx.arange(length + 2), [live])
    saved = prefixes.caches[0][0]
    assert isinstance(saved, KVCache)
    _check(saved, original, capacity)
    _check(live, original, 256)

    query = mx.arange(300)
    restored, remaining, index = prefixes.get_kv_cache(Model(), query)
    assert index == 0 and mx.array_equal(remaining, query[length:])
    branch = restored[0]
    assert isinstance(branch, KVCache)
    _write(branch, remaining, heads)
    _check(branch, query, length + 256)
    _check(saved, original, capacity)
    _check(live, original, 256)


def test_update_compacts_only_the_saved_copy() -> None:
    prefixes = KVPrefixCache(None)
    live = KVCache()
    _write(live, mx.arange(50), 1)
    prefixes.add_kv_cache(mx.arange(50), [live])
    _write(live, mx.arange(50, 100), 1)
    prefixes.update_kv_cache(0, mx.arange(100), [live], None, restore_pos=50)
    saved = prefixes.caches[0][0]
    assert isinstance(saved, KVCache)
    _check(saved, mx.arange(100), 100)
    _check(live, mx.arange(100), 256)


def test_group_keeps_original_buffer_layout() -> None:
    prefixes = KVPrefixCache(cast(mx.distributed.Group, object()))
    live = KVCache()
    _write(live, mx.arange(50), 1)
    prefixes.add_kv_cache(mx.arange(50), [live])
    saved = prefixes.caches[0][0]
    assert isinstance(saved, KVCache)
    _check(saved, mx.arange(50), 256)


def test_update_evicts_stale_entries_without_dropping_updated_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prefixes = KVPrefixCache(None)
    pressure = 0.0
    monkeypatch.setattr(prefixes, "get_memory_used_percentage", lambda: pressure)

    clear_calls = 0
    real_clear_cache = mx.clear_cache

    def _counting_clear_cache() -> None:
        nonlocal clear_calls
        clear_calls += 1
        real_clear_cache()

    monkeypatch.setattr(mx, "clear_cache", _counting_clear_cache)

    stale = KVCache()
    _write(stale, mx.arange(10), 1)
    prefixes.add_kv_cache(mx.arange(10), [stale])

    active = KVCache()
    _write(active, mx.arange(100, 150), 1)
    prefixes.add_kv_cache(mx.arange(100, 150), [active])
    assert len(prefixes.caches) == 2

    # Simulate memory pressure during in-place growth of the second entry:
    # the stale entry must be evicted with mx.clear_cache(), while the freshly
    # updated slot stays protected even if pressure remains above threshold.
    pressure = 0.99
    _write(active, mx.arange(150, 200), 1)
    prefixes.update_kv_cache(1, mx.arange(100, 200), [active], None, restore_pos=50)

    assert len(prefixes.caches) == 1
    assert clear_calls == 1
    assert mx.array_equal(prefixes.prompts[0], mx.arange(100, 200))


def test_group_update_skips_distributed_eviction_collective(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multi-node update_kv_cache must not enter an extra all_gather collective."""
    prefixes = KVPrefixCache(cast(mx.distributed.Group, object()))
    calls = 0

    def _forbid_collective() -> float:
        nonlocal calls
        calls += 1
        return 0.0

    monkeypatch.setattr(prefixes, "get_memory_used_percentage", _forbid_collective)

    first = KVCache()
    _write(first, mx.arange(10), 1)
    prefixes.add_kv_cache(mx.arange(10), [first])
    second = KVCache()
    _write(second, mx.arange(100, 150), 1)
    prefixes.add_kv_cache(mx.arange(100, 150), [second])
    assert calls == 1  # add_kv_cache checked once when len(caches) > 0

    _write(second, mx.arange(150, 200), 1)
    prefixes.update_kv_cache(1, mx.arange(100, 200), [second], None, restore_pos=50)
    assert calls == 1  # update_kv_cache must NOT add a distributed collective
