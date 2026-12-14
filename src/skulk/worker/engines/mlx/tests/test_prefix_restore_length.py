"""Prefix matching must never skip input beyond the stored KV positions."""

import mlx.core as mx
import pytest
from mlx_lm.models.cache import KVCache

from skulk.shared.types.mlx import Model
from skulk.worker.engines.mlx.cache import KVPrefixCache


def _layer(offset: int) -> KVCache:
    layer = KVCache()
    # The backing buffer has spare capacity. Only the offset is authoritative.
    data = mx.arange(256, dtype=mx.float32).reshape(1, 1, 256, 1)
    layer.state = (data, -data, offset)
    return layer


@pytest.fixture
def prefixes(monkeypatch: pytest.MonkeyPatch) -> KVPrefixCache:
    """Supply an empty local prefix cache with pressure eviction disabled."""

    def no_pressure() -> float:
        return 0.0

    store = KVPrefixCache(None)
    monkeypatch.setattr(store, "get_memory_used_percentage", no_pressure)
    return store


@pytest.mark.parametrize("reserved", [1, 2])
@pytest.mark.parametrize("length", [64, 81, 82, 83, 120])
def test_restore_only_computed_tokens(
    prefixes: KVPrefixCache, reserved: int, length: int
) -> None:
    """A repeat, short branch or extension must replay all missing prompt tokens."""
    parent = mx.arange(82)
    query = mx.arange(length)
    stored = 82 - reserved
    prefixes.add_kv_cache(parent, [_layer(stored), _layer(stored)])
    cache, suffix, index = prefixes.get_kv_cache(Model(), query)
    assert index == 0
    expected = min(stored, length - 1)
    assert mx.array_equal(suffix, query[expected:])
    for layer in cache:
        assert isinstance(layer, KVCache)
        assert layer.offset == expected
        assert layer.offset + len(suffix) == length
    assert len(prefixes.prompts[0]) == 82


def test_best_computed_match_beats_incomplete_exact_key(
    prefixes: KVPrefixCache,
) -> None:
    """A matching token key alone cannot terminate the search early."""
    query = mx.arange(82)
    prefixes.add_kv_cache(query, [_layer(80)])
    prefixes.add_kv_cache(mx.arange(90), [_layer(88)])
    _, suffix, index = prefixes.get_kv_cache(Model(), query)
    assert index == 1
    assert mx.array_equal(suffix, query[81:])


def test_replaced_prefix_uses_new_offset(prefixes: KVPrefixCache) -> None:
    """Updating an entry must also update the length that can be reused."""
    prefixes.add_kv_cache(mx.arange(60), [_layer(59)])
    prefixes.update_kv_cache(0, mx.arange(90), [_layer(88)], None, restore_pos=59)
    _, suffix, index = prefixes.get_kv_cache(Model(), mx.arange(100))
    assert index == 0
    assert mx.array_equal(suffix, mx.arange(88, 100))


def test_shortest_layer_bounds_the_restore(prefixes: KVPrefixCache) -> None:
    """No layer can supply context beyond its own computed offset."""
    prefixes.add_kv_cache(mx.arange(82), [_layer(81), _layer(80)])
    restored, suffix, _ = prefixes.get_kv_cache(Model(), mx.arange(90))
    assert mx.array_equal(suffix, mx.arange(80, 90))
    for layer in restored:
        assert isinstance(layer, KVCache)
        assert layer.offset == 80
